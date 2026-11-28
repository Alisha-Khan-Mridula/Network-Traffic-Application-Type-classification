"""
ET-BERT classifier with optional bottleneck adapters, LoRA, and layer freezing.
Adapters/LoRA are injected AFTER the pretrained weights load, so checkpoint keys still match.
"""
import math
import random
import argparse
import torch
import torch.nn as nn
from uer.layers import *
from uer.encoders import *
from uer.utils.vocab import Vocab
from uer.utils.constants import *
from uer.utils import *
from uer.utils.optimizers import *
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.model_saver import save_model
from uer.opts import finetune_opts
import tqdm
import numpy as np


# ----------------------------------------------------------------------------
# New modules: adapter, FFN wrapper, LoRA
# ----------------------------------------------------------------------------
class Adapter(nn.Module):
    """Bottleneck adapter: x + up(act(down(x))). Zero-init 'up' => identity at start."""
    def __init__(self, hidden_size, bottleneck, dropout=0.0):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck)
        self.up = nn.Linear(bottleneck, hidden_size)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.drop(self.act(self.down(x))))


class FFNWithAdapter(nn.Module):
    """Wraps the original feed-forward; adapter is applied to its output,
    i.e. before the layer's dropout / residual add / layer norm."""
    def __init__(self, ffn, hidden_size, bottleneck, dropout=0.0):
        super().__init__()
        self.ffn = ffn
        self.adapter = Adapter(hidden_size, bottleneck, dropout)

    def forward(self, x):
        return self.adapter(self.ffn(x))


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B A x ; B is zero-init => identity at start."""
    def __init__(self, base, r, alpha, dropout=0.0):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = (self.drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return self.base(x) + delta * self.scaling


def is_new_param(name):
    return ("adapter" in name or "lora_" in name
            or name.startswith("output_layer") or "attn_pool" in name)


def apply_peft(args, model):
    """Inject adapters / LoRA and set requires_grad. Call AFTER loading pretrained weights."""
    if not hasattr(model.encoder, "transformer"):
        raise ValueError("apply_peft expects a transformer encoder (--encoder transformer).")
    layers = model.encoder.transformer

    for layer in layers:
        if args.adapter_dim > 0:
            layer.feed_forward = FFNWithAdapter(
                layer.feed_forward, args.hidden_size, args.adapter_dim, args.adapter_dropout)
        if args.lora_r > 0:
            lin = layer.self_attn.linear_layers      # [query, key, value]
            lin[0] = LoRALinear(lin[0], args.lora_r, args.lora_alpha, args.lora_dropout)  # Q
            lin[2] = LoRALinear(lin[2], args.lora_r, args.lora_alpha, args.lora_dropout)  # V

    # Freezing.
    if args.freeze_base:
        for n, p in model.named_parameters():
            p.requires_grad = is_new_param(n)
    elif args.freeze_layers > 0:
        prefixes = ["encoder.transformer.{}.".format(i) for i in range(args.freeze_layers)]
        for n, p in model.named_parameters():
            if n.startswith("embedding.") or any(n.startswith(pf) for pf in prefixes):
                if not is_new_param(n):
                    p.requires_grad = False

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable params: {:,} / {:,} ({:.2f}%)".format(trainable, total, 100.0 * trainable / total))


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class Classifier(nn.Module):
    def __init__(self, args):
        super(Classifier, self).__init__()
        self.embedding = str2embedding[args.embedding](args, len(args.tokenizer.vocab))
        self.encoder = str2encoder[args.encoder](args)
        self.labels_num = args.labels_num
        self.pooling = args.pooling
        self.soft_targets = args.soft_targets
        self.soft_alpha = args.soft_alpha
        self.label_smoothing = args.label_smoothing
        if self.pooling == "attn":
            self.attn_pool = nn.Linear(args.hidden_size, 1)
        self.cls_dropout = nn.Dropout(args.cls_dropout)
        self.output_layer_1 = nn.Linear(args.hidden_size, args.hidden_size)
        self.output_layer_2 = nn.Linear(args.hidden_size, self.labels_num)

    def forward(self, src, tgt, seg, soft_tgt=None):
        """
        Args:
            src: [batch_size x seq_length]
            tgt: [batch_size]
            seg: [batch_size x seq_length]  (0 = padding)
        """
        emb = self.embedding(src, seg)
        output = self.encoder(emb, seg)

        mask = (seg > 0).unsqueeze(-1)  # [B, L, 1]
        if self.pooling == "mean":
            m = mask.float()
            output = (output * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        elif self.pooling == "max":
            output = output.masked_fill(~mask, -1e4).max(dim=1)[0]
        elif self.pooling == "last":
            output = output[:, -1, :]
        elif self.pooling == "attn":
            w = self.attn_pool(output).masked_fill(~mask, -1e4)
            w = torch.softmax(w, dim=1)
            output = (w * output).sum(dim=1)
        else:
            output = output[:, 0, :]

        output = self.cls_dropout(torch.tanh(self.output_layer_1(output)))
        logits = self.output_layer_2(output)

        if tgt is not None:
            ce = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
            if self.soft_targets and soft_tgt is not None:
                loss = self.soft_alpha * nn.MSELoss()(logits, soft_tgt) + \
                       (1 - self.soft_alpha) * ce(logits, tgt.view(-1))
            else:
                loss = ce(logits, tgt.view(-1))
            return loss, logits
        else:
            return None, logits


def count_labels_num(path):
    labels_set, columns = set(), {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line.strip().split("\t")
            label = int(line[columns["label"]])
            labels_set.add(label)
    return len(labels_set)


def load_or_initialize_parameters(args, model):
    if args.pretrained_model_path is not None:
        # Initialize with pretrained model.
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location={'cuda:1':'cuda:0', 'cuda:2':'cuda:0', 'cuda:3':'cuda:0'}), strict=False)
    else:
        # Initialize with normal distribution.
        for n, p in list(model.named_parameters()):
            if "gamma" not in n and "beta" not in n:
                p.data.normal_(0, 0.02)


def build_optimizer(args, model):
    base_decay, base_nodecay, new_params = [], [], []
    no_decay = ['bias', 'gamma', 'beta']
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_new_param(n):
            new_params.append(p)
        elif any(nd in n for nd in no_decay):
            base_nodecay.append(p)
        else:
            base_decay.append(p)

    new_lr = args.peft_lr if args.peft_lr > 0 else args.learning_rate
    optimizer_grouped_parameters = []
    if base_decay:
        optimizer_grouped_parameters.append({'params': base_decay, 'weight_decay_rate': 0.01, 'lr': args.learning_rate})
    if base_nodecay:
        optimizer_grouped_parameters.append({'params': base_nodecay, 'weight_decay_rate': 0.0, 'lr': args.learning_rate})
    if new_params:
        optimizer_grouped_parameters.append({'params': new_params, 'weight_decay_rate': 0.0, 'lr': new_lr})

    if args.optimizer in ["adamw"]:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate, correct_bias=False)
    else:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate,
                                                  scale_parameter=False, relative_step=False)
    if args.scheduler in ["constant"]:
        scheduler = str2scheduler[args.scheduler](optimizer)
    elif args.scheduler in ["constant_with_warmup"]:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup)
    else:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup, args.train_steps)
    return optimizer, scheduler


def batch_loader(batch_size, src, tgt, seg, soft_tgt=None):
    instances_num = src.size()[0]
    for i in range(instances_num // batch_size):
        src_batch = src[i * batch_size : (i + 1) * batch_size, :]
        tgt_batch = tgt[i * batch_size : (i + 1) * batch_size]
        seg_batch = seg[i * batch_size : (i + 1) * batch_size, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[i * batch_size : (i + 1) * batch_size, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch, None
    if instances_num > instances_num // batch_size * batch_size:
        src_batch = src[instances_num // batch_size * batch_size :, :]
        tgt_batch = tgt[instances_num // batch_size * batch_size :]
        seg_batch = seg[instances_num // batch_size * batch_size :, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[instances_num // batch_size * batch_size :, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch, None


def read_dataset(args, path):
    dataset, columns = [], {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line[:-1].split("\t")
            tgt = int(line[columns["label"]])
            if args.soft_targets and "logits" in columns.keys():
                soft_tgt = [float(value) for value in line[columns["logits"]].split(" ")]
            if "text_b" not in columns:  # Sentence classification.
                text_a = line[columns["text_a"]]
                src = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a))
                seg = [1] * len(src)
            else:  # Sentence-pair classification.
                text_a, text_b = line[columns["text_a"]], line[columns["text_b"]]
                src_a = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a) + [SEP_TOKEN])
                src_b = args.tokenizer.convert_tokens_to_ids(args.tokenizer.tokenize(text_b) + [SEP_TOKEN])
                src = src_a + src_b
                seg = [1] * len(src_a) + [2] * len(src_b)

            if len(src) > args.seq_length:
                src = src[: args.seq_length]
                seg = seg[: args.seq_length]
            while len(src) < args.seq_length:
                src.append(0)
                seg.append(0)
            if args.soft_targets and "logits" in columns.keys():
                dataset.append((src, tgt, seg, soft_tgt))
            else:
                dataset.append((src, tgt, seg))

    return dataset


def train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch=None):
    model.zero_grad()

    src_batch = src_batch.to(args.device)
    tgt_batch = tgt_batch.to(args.device)
    seg_batch = seg_batch.to(args.device)
    if soft_tgt_batch is not None:
        soft_tgt_batch = soft_tgt_batch.to(args.device)

    loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
    if torch.cuda.device_count() > 1:
        loss = torch.mean(loss)

    if args.fp16:
        with args.amp.scale_loss(loss, optimizer) as scaled_loss:
            scaled_loss.backward()
    else:
        loss.backward()

    optimizer.step()
    scheduler.step()

    return loss


def evaluate(args, dataset, print_confusion_matrix=False):
    src = torch.LongTensor([sample[0] for sample in dataset])
    tgt = torch.LongTensor([sample[1] for sample in dataset])
    seg = torch.LongTensor([sample[2] for sample in dataset])

    batch_size = args.batch_size

    correct = 0
    confusion = torch.zeros(args.labels_num, args.labels_num, dtype=torch.long)

    args.model.eval()

    for i, (src_batch, tgt_batch, seg_batch, _) in enumerate(batch_loader(batch_size, src, tgt, seg)):
        src_batch = src_batch.to(args.device)
        tgt_batch = tgt_batch.to(args.device)
        seg_batch = seg_batch.to(args.device)
        with torch.no_grad():
            _, logits = args.model(src_batch, tgt_batch, seg_batch)
        pred = torch.argmax(nn.Softmax(dim=1)(logits), dim=1)
        gold = tgt_batch
        for j in range(pred.size()[0]):
            confusion[pred[j], gold[j]] += 1
        correct += torch.sum(pred == gold).item()

    if print_confusion_matrix:
        print("Confusion matrix:")
        print(confusion)
        cf_array = confusion.numpy()
        with open(args.confusion_path, 'w') as f:      # was a hardcoded /data2/... path
            for cf_a in cf_array:
                f.write(str(cf_a) + '\n')
        print("Report precision, recall, and f1:")
        eps = 1e-9
        f1_list = []
        for i in range(confusion.size()[0]):
            p = confusion[i, i].item() / (confusion[i, :].sum().item() + eps)
            r = confusion[i, i].item() / (confusion[:, i].sum().item() + eps)
            f1 = 0 if (p + r) == 0 else 2 * p * r / (p + r)
            f1_list.append(f1)
            print("Label {}: {:.3f}, {:.3f}, {:.3f}".format(i, p, r, f1))
        print("Macro-F1: {:.4f}".format(float(np.mean(f1_list))))

    print("Acc. (Correct/Total): {:.4f} ({}/{}) ".format(correct / len(dataset), correct, len(dataset)))
    return correct / len(dataset), confusion


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    finetune_opts(parser)

    parser.add_argument("--pooling", choices=["mean", "max", "first", "last", "attn"], default="first",
                        help="Pooling type.")

    parser.add_argument("--tokenizer", choices=["bert", "char", "space"], default="bert",
                        help="Specify the tokenizer."
                             "Original Google BERT uses bert tokenizer on Chinese corpus."
                             "Char tokenizer segments sentences into characters."
                             "Space tokenizer segments sentences into words according to space."
                             )

    parser.add_argument("--soft_targets", action='store_true', help="Train model with logits.")
    parser.add_argument("--soft_alpha", type=float, default=0.5, help="Weight of the soft targets loss.")

    # Extra options for this version.
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing (e.g. 0.1).")
    parser.add_argument("--cls_dropout", type=float, default=0.1, help="Dropout on the classifier head.")
    parser.add_argument("--confusion_path", type=str, default="confusion_matrix.txt")

    # Adapter / LoRA / freezing.
    parser.add_argument("--adapter_dim", type=int, default=0, help="Adapter bottleneck size (0 = off, e.g. 64).")
    parser.add_argument("--adapter_dropout", type=float, default=0.0)
    parser.add_argument("--lora_r", type=int, default=0, help="LoRA rank on Q and V (0 = off, e.g. 8).")
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--freeze_base", action='store_true',
                        help="Train only adapters/LoRA/head; freeze all pretrained weights.")
    parser.add_argument("--freeze_layers", type=int, default=0,
                        help="Freeze embeddings and the bottom N transformer layers.")
    parser.add_argument("--peft_lr", type=float, default=0.0,
                        help="LR for new params (adapters, LoRA, head). 0 = same as --learning_rate.")

    args = parser.parse_args()

    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)

    set_seed(args.seed)

    # Count the number of labels.
    args.labels_num = count_labels_num(args.train_path)

    # Build tokenizer.
    args.tokenizer = str2tokenizer[args.tokenizer](args)

    # Build classification model.
    model = Classifier(args)

    # Load pretrained weights FIRST, then inject adapters/LoRA so keys still match.
    load_or_initialize_parameters(args, model)
    apply_peft(args, model)

    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)

    # Training phase.
    trainset = read_dataset(args, args.train_path)
    random.shuffle(trainset)
    instances_num = len(trainset)
    batch_size = args.batch_size

    src = torch.LongTensor([example[0] for example in trainset])
    tgt = torch.LongTensor([example[1] for example in trainset])
    seg = torch.LongTensor([example[2] for example in trainset])
    if args.soft_targets:
        soft_tgt = torch.FloatTensor([example[3] for example in trainset])
    else:
        soft_tgt = None

    args.train_steps = int(instances_num * args.epochs_num / batch_size) + 1

    print("Batch size: ", batch_size)
    print("The number of training instances:", instances_num)

    optimizer, scheduler = build_optimizer(args, model)

    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
        args.amp = amp

    if torch.cuda.device_count() > 1:
        print("{} GPUs are available. Let's use them.".format(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model)
    args.model = model

    total_loss, result, best_result = 0.0, 0.0, 0.0

    print("Start training.")

    for epoch in tqdm.tqdm(range(1, args.epochs_num + 1)):
        model.train()
        for i, (src_batch, tgt_batch, seg_batch, soft_tgt_batch) in enumerate(batch_loader(batch_size, src, tgt, seg, soft_tgt)):
            loss = train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch)
            total_loss += loss.item()
            if (i + 1) % args.report_steps == 0:
                print("Epoch id: {}, Training steps: {}, Avg loss: {:.3f}".format(epoch, i + 1, total_loss / args.report_steps))
                total_loss = 0.0

        result = evaluate(args, read_dataset(args, args.dev_path))
        if result[0] > best_result:
            best_result = result[0]
            save_model(model, args.output_model_path)

    # Evaluation phase.
    if args.test_path is not None:
        print("Test set evaluation.")
        if torch.cuda.device_count() > 1:
            model.module.load_state_dict(torch.load(args.output_model_path))
        else:
            model.load_state_dict(torch.load(args.output_model_path))
        evaluate(args, read_dataset(args, args.test_path), True)


if __name__ == "__main__":
    main()
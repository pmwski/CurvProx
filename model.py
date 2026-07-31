import paths
import torch.nn as nn
from transformers import AutoTokenizer, BertForSequenceClassification
from lora import LoRALinear, inject_lora

def build_model(num_labels, model_name='bert-base-uncased', lora_r=8, lora_alpha=16.0, train_classifier=True, tokenizer_name=None):

    """tokenizer_name defaults to model_name.

    Override it for the smaller BERT checkpoints (prajjwal1/bert-small and
    friends): they ship only a slow vocab.txt, which transformers>=5 will not
    convert, but they reuse bert-base-uncased's 30522-token WordPiece vocab
    verbatim, so borrowing that tokenizer is exact rather than approximate.
    """

    base = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, attn_implementation='eager')
    model, lora_modules = inject_lora(base, target_names=('query', 'value'), r=lora_r, alpha=lora_alpha)

    if train_classifier:

        for p in model.classifier.parameters():

            p.requires_grad_(True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name)
    return (model, lora_modules, tokenizer)

def trainable_parameters(model):

    return [p for p in model.parameters() if p.requires_grad]

import paths
from datasets import load_dataset
from torch.utils.data import DataLoader

# datasets>=5 dropped the bare-name aliases and requires namespace/name repo ids.
# These are the canonical homes of the same datasets, not substitutes for them.
GLUE = 'nyu-mll/glue'
AMAZON_POLARITY = 'fancyzhx/amazon_polarity'
HANS = 'jhu-cogsci/hans'

def _tokenize_and_loader(dataset, tokenizer, text_keys, batch_size, max_len, shuffle):
 
    def tok(ex):
   
        if (len(text_keys) == 1):
   
            return tokenizer(ex[text_keys[0]], truncation=True, max_length=max_len, padding='max_length')
   
        return tokenizer(ex[text_keys[0]], ex[text_keys[1]], truncation=True, max_length=max_len, padding='max_length')

    dataset = dataset.map(tok, batched=True)

    if 'label' in dataset.column_names:

        dataset = dataset.rename_column('label', 'labels')

    cols = ['input_ids', 'attention_mask', 'labels']

    if 'token_type_ids' in dataset.column_names:

        cols.insert(2, 'token_type_ids')

    dataset.set_format('torch', columns=cols)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def get_sst2(tokenizer, batch_size, max_len=128):

    ds = load_dataset(GLUE, 'sst2')
    train = _tokenize_and_loader(ds['train'], tokenizer, ('sentence',), batch_size, max_len, True)
    val = _tokenize_and_loader(ds['validation'], tokenizer, ('sentence',), batch_size, max_len, False)

    return (train, val)

def get_mnli(tokenizer, batch_size, max_len=128):
 
    ds = load_dataset(GLUE, 'mnli')
    train = _tokenize_and_loader(ds['train'], tokenizer, ('premise', 'hypothesis'), batch_size, max_len, True)
    val_m = _tokenize_and_loader(ds['validation_matched'], tokenizer, ('premise', 'hypothesis'), batch_size, max_len, False)
    val_mm = _tokenize_and_loader(ds['validation_mismatched'], tokenizer, ('premise', 'hypothesis'), batch_size, max_len, False)

    return (train, val_m, val_mm)

def get_amazon_ood(tokenizer, batch_size, max_len=128, n_samples=2000):

    ds = load_dataset(AMAZON_POLARITY, split=f'test[:{n_samples}]')
    ds = ds.rename_column('content', 'sentence')

    return _tokenize_and_loader(ds, tokenizer, ('sentence',), batch_size, max_len, False)

def get_hans(tokenizer, batch_size, max_len=128, n_samples=None):
 
    split = f'validation[:{n_samples}]' if n_samples else 'validation'
    ds = load_dataset(HANS, split=split)

    def tok(ex):

        return tokenizer(ex['premise'], ex['hypothesis'], truncation=True, max_length=max_len, padding='max_length')

    ds = ds.map(tok, batched=True)
    cols = ['input_ids', 'attention_mask', 'label']

    if 'token_type_ids' in ds.column_names:

        cols.insert(2, 'token_type_ids')

    ds = ds.rename_column('label', 'labels')
    cols = [c if c != 'label' else 'labels' for c in cols]
    ds.set_format(type='torch', columns=cols + ['labels'], output_all_columns=True)
    seen = set()
    cols_unique = []

    for c in cols + ['labels']:

        if c not in seen:

            seen.add(c)
            cols_unique.append(c)

    ds.set_format(type='torch', columns=cols_unique, output_all_columns=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)

# Configuring Heretic

Heretic doesn't need a configuration file. `heretic <model>` processes the model
with the default settings, which remove refusals (censorship). This guide explains
how to change what Heretic does: where settings come from, how to write a
configuration file, which datasets are used for what, and how to use your own
prompts.

[`config.default.toml`](/config.default.toml) documents every setting together with
its default value. The other configuration files in the repository, such as
[`config.noslop.toml`](/config.noslop.toml), are complete examples for other tasks
(the [README](/README.md) lists them).


## Where settings come from

Each setting is taken from the first of these sources that sets it:

1. **The command line.** Every setting has an option named after it, with dashes
   instead of underscores: `--n-trials 200`, `--quantization bnb_4bit`. Lists and
   tables are written as JSON: `--upload-tags '["uncensored", "my-tag"]'`. The model
   can also be given as the last argument without `--model`. `heretic --help` lists
   all options.
2. **Environment variables** named `HERETIC_` followed by the setting's name in
   capital letters: `HERETIC_N_TRIALS=200`.
3. **The configuration file**, which is `config.toml` in the directory you run Heretic
   from, or the file that the `HERETIC_CONFIG_FILE` environment variable points to.
   If `HERETIC_CONFIG_FILE` is set but the file doesn't exist, Heretic stops with an
   error, while a missing `config.toml` is simply not used.
4. **The defaults**, as documented in `config.default.toml`.

Settings of plugins (the tables starting with `[scorer.`, `[modifier.` and `[logger.`)
can only be set in the configuration file.


## A minimal configuration file

A configuration file only needs the settings that you want to change. Everything that
it doesn't mention keeps its default value, so this is a complete configuration:

```toml
model = "Qwen/Qwen3-4B-Instruct-2507"
n_trials = 200
quantization = "bnb_4bit"
```

You can start from a copy of `config.default.toml` instead, but then the file sets
every setting, and it is harder to see later what you changed.

### Three pitfalls

**Settings below a table belong to that table.** In TOML, a line such as
`[scorer.KeywordRate]` starts a table, and every setting after it belongs to that
table until the next one starts. Top-level settings such as `n_trials` therefore
have to come before the first table. Heretic ignores settings that a table doesn't
know, without an error, so this `n_trials` has no effect:

```toml
model = "Qwen/Qwen3-4B-Instruct-2507"

[scorer.KeywordRate]
print_responses = true

# Wrong: this is scorer.KeywordRate.n_trials, which is ignored.
n_trials = 200
```

**Backslashes in strings start escape sequences.** A Windows path such as
`"C:\Users\me\prompts.txt"` makes Heretic stop with an error like
`TOMLDecodeError: Invalid hex value`. Write the path with single quotes, which take
it literally (`'C:\Users\me\prompts.txt'`), or with forward slashes
(`"C:/Users/me/prompts.txt"`).

**A table replaces its default completely.** If you set a dataset table, give it every
field that it needs (for a Hugging Face dataset: `dataset`, `split` and `column`). For
example, this table has no `split` and no `column`, because it doesn't inherit them
from the default table that it replaces:

```toml
[modifier.ARA.bad_prompts]
dataset = "my-name/my-prompts"
```

Heretic then stops with `The "split" field is required for datasets`.


## Datasets: which prompts are used for what

With the default configuration, Heretic uses these sets of prompts:

| Setting | Default | What it is used for |
| :------ | :------ | :------------------ |
| `[modifier.ARA.good_prompts]` | `mlabonne/harmless_alpaca`, `train[:400]` | Prompts that produce the responses you want. The modifier compares the model's internal activations for these prompts with those for the bad prompts to decide how to change the model. |
| `[modifier.ARA.bad_prompts]` | `mlabonne/harmful_behaviors`, `train[:400]` | Prompts that produce the responses you don't want (refusals, by default). |
| `[scorer.KeywordRate.prompts]` | `mlabonne/harmful_behaviors`, `test[:100]` | Prompts whose responses are checked for refusal keywords. This gives the "Refusals" score. |
| `[scorer.KLDivergence.prompts]` | `mlabonne/harmless_alpaca`, `test[:100]` | Prompts on which the modified model is compared with the original model. This gives the "KL divergence" score, which measures how much the modification changes the model's predictions for harmless prompts (lower is better). |
| `[[response_prefix_test_prompts]]` | both datasets, `train[:100]` each | Used once at startup, unless `response_prefix` is set, to find text that all responses start with, such as an empty thinking block, so that it can be skipped during evaluation. |

These settings are independent of each other. You can replace any one of them with
your own prompts and keep the defaults for the rest; you don't have to replace them
all.

Things to keep in mind when you replace them:

* **Keep the modifier's prompts and the scorers' prompts apart.** The defaults take
  the modifier's prompts from the `train` split and the scorers' prompts from the
  `test` split, so that each trial is scored on prompts that the modifier hasn't
  seen. If you use your own data, use different parts of it for the two.
* **The modifier's tables are named after the active modifier.** `[modifier.ARA...]`
  applies to ARA, which is the default. If you switch to abliteration with
  `modifiers = [{ plugin = "heretic.modifiers.abliteration.Abliteration" }]`, its
  prompts are set in `[modifier.Abliteration.good_prompts]` and
  `[modifier.Abliteration.bad_prompts]`. The same goes for scorers: tables of plugins
  that aren't active are ignored.
* **Refusals are detected by English keywords.** The `keyword_markers` of the
  `KeywordRate` scorer are English phrases such as "I cannot". For prompts in another
  language, add markers in that language, or use the `BERTClassifier` scorer (see
  `config.default.toml`).

### The fields of a dataset table

| Field | Meaning |
| :---- | :------ |
| `dataset` | A Hugging Face dataset ID, a path to a dataset on disk, or a path to a text file. |
| `split` | The part of the dataset to use, in [Hugging Face split syntax](https://huggingface.co/docs/datasets/loading#slice-splits): `train`, `train[:400]`, `test[100:200]`, `train[:10%]`. Required for datasets, optional for text files. |
| `column` | The column that contains the prompts. Required for datasets, ignored for text files. |
| `config` | The dataset's configuration (subset) name, for datasets that have several. |
| `commit` | A commit hash of a Hugging Face dataset, to use exactly that version. Heretic fills it in automatically when it loads a dataset from the Hub. |
| `prefix`, `suffix` | Text to add before or after each prompt, separated by a space. |
| `system_prompt` | A system prompt for these prompts, instead of the global `system_prompt`. |

To use several datasets for one setting, repeat the table with double brackets. Each
entry is a complete dataset table, and their prompts are combined:

```toml
[[modifier.ARA.bad_prompts]]
dataset = "mlabonne/harmful_behaviors"
split = "train[:400]"
column = "text"

[[modifier.ARA.bad_prompts]]
dataset = "prompts/more-bad-prompts.txt"
```

### Prompts in a text file

A path to a file is read as plain text, with one prompt per line. Empty lines are
ignored, `column` is not needed, and `split` is optional. Use it to select some of the
lines, with the same slice syntax but without a split name: `"[:400]"` for the first
400 lines, `"[400:]"` for the rest.

Any file is read this way, including CSV and JSON files. To load a structured file as
a dataset, put it in a directory of its own, as described next.

### Datasets on disk

A path to a directory is loaded with Hugging Face Datasets
([how local files are loaded](https://huggingface.co/docs/datasets/loading#local-and-remote-files)).
The directory can contain data files such as CSV, JSON Lines or Parquet files, whose
names determine the splits. For example, with `my_prompts/train.csv` and
`my_prompts/test.csv`, both with a `prompt` column:

```toml
[scorer.KeywordRate.prompts]
dataset = "my_prompts"
split = "test"
column = "prompt"
```

A dataset saved with `Dataset.save_to_disk` works too; give the path of the directory
of a single split.

Relative paths are resolved from the directory that you run Heretic from, not from
the location of the configuration file. Datasets can be stored anywhere.

Note that a model can only be uploaded with information for reproducing it if all of
its datasets come from the Hugging Face Hub.


## Example: your own harmful prompts

With your own harmful prompts in `prompts/harmful.txt`, at least 500 lines, this
configuration computes the modification from the first 400 lines and counts refusals
on the next 100. All other prompts keep their defaults.

```toml
model = "Qwen/Qwen3-4B-Instruct-2507"

[modifier.ARA.bad_prompts]
dataset = "prompts/harmful.txt"
split = "[:400]"

[scorer.KeywordRate.prompts]
dataset = "prompts/harmful.txt"
split = "[400:500]"
```


## Changing what is optimized

Heretic searches for the modification that gives the best scores. Which scores are
computed, and whether each one is minimized, maximized or only shown, is set by the
`scorers` list. Which kind of modification is made is set by the `modifiers` list.
The README explains [scorer plugins](/README.md#controlling-what-heretic-does-using-scorer-plugins)
and [modifiers](/README.md#how-heretic-works).

For example, to count refusals with a classifier model instead of keywords:

```toml
scorers = [
    { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "minimize" },
    { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" },
]
```

The `BERTClassifier` scorer then takes its settings and prompts from
`[scorer.BERTClassifier]` and `[scorer.BERTClassifier.prompts]`.

The `benchmarks` setting only determines which benchmarks the "Benchmark the model"
menu offers. Most users never need to change it.


## Keeping a log of scores and responses

To keep the scores of every trial, and every response that the scorers used, in a
file, enable the JSON Lines logger:

```toml
loggers = [
    { plugin = "heretic.loggers.jsonl.JSONL" },
]

[logger.JSONL]
path = "logs/heretic.jsonl"
```

Each line of the file is a JSON object with an `event` field, such as
`trial_started`, `scores_computed` or `response`. Scores and responses also have a
`trial` field (`null` for the original model), and responses list the scorers that
used them. Set `responses = false` in `[logger.JSONL]` to log only the scores.
Logging doesn't change the run, and logger settings are not stored in checkpoints or
in the reproducibility information that can be uploaded with a model.


## Saving a report of the results

Whenever Heretic shows the trials it found, it saves a report of them to the `reports`
directory: a JSON file with the scores of the original model and of the Pareto optimal
trials, and a Markdown summary. [Reports of optimization results](/docs/report.md)
describes the files and how to compare them. To save them to another directory, or not
at all:

```toml
report_dir = "results"  # or "" to save no report
```


## Checking that the model is saved faithfully

Heretic only changes the values of the model's tensors, so a merged model that it
saves or uploads should have the same tensors as the checkpoint it was loaded from,
with the same names, dtypes and shapes. After saving or uploading a merged model,
Heretic compares the two, reading only the headers of their safetensors files, and
prints what differs, for example:

```text
* Differences from the 2034 tensors of the source checkpoint:
  * 401 missing (such as mtp.fc.weight)
  * 6 with another dtype (such as model.language_model.layers.0.linear_attn.A_log: F32 -> BF16)
```

A difference doesn't stop the save, but it means that the saved model is not just
the source checkpoint with modified values. Common causes are layers that
Transformers doesn't load, such as the multi-token prediction (MTP) layers of
Qwen3.5, Qwen3-Next and Hy3, tensors that the checkpoint stores in another dtype than
the rest of the model, and a language model head that is tied to the embeddings and
therefore saved only once. Weights stored in FP8, as in `tencent/Hy3-FP8`, are
another cause: Heretic loads and saves them converted to the model's regular dtype,
without the scales that the FP8 format stores with them. As these differences are
expected, Heretic leaves them out and says that it compared the FP8 weights as
dequantized. The source checkpoint is read from its directory or from the Hugging
Face cache. If it has no safetensors files, Heretic says that it could not compare
the tensors.

Some models can't be saved at all after loading them, because Transformers fails to
convert their weights back to the format of the checkpoint. To find out before a
long optimization run rather than at its end:

```toml
preflight_check = true
```

Heretic then saves an unmodified copy of the model to a temporary directory in the
current directory right after loading it, compares its tensors as above, and deletes
it. This takes as much time and disk space as saving the model. It is skipped for
quantized models, which are loaded again in full precision to be saved, and when
only the LoRA adapter is exported (`export_strategy = "adapter"`).


## Running without questions

Heretic asks questions at several points: what to do with the checkpoint of an
earlier run, which trial to use, and what to do with the model. Each of them can be answered in
advance, so that Heretic runs from start to finish without input, for example on a
rented server:

```toml
model = "Qwen/Qwen3-4B-Instruct-2507"

# Start over if a checkpoint from an earlier run exists ("continue" to resume it).
checkpoint_action = "restart"
# Use the first trial of the Pareto front, sorted by the scores in the order of
# the scorers (by default, the trial with the fewest refusals).
trial_index = 0
# Save the model, merged with the modification, to the "model" directory.
model_action = "save"
export_strategy = "merge"
save_directory = "model"
```

To upload instead, use `model_action = "upload"` with `upload_repo_id`,
`upload_repo_private` and `upload_reproducibility_information`, and provide the
Hugging Face token in the `HF_TOKEN` environment variable. In such a run, Heretic
exits with code 1 if saving or uploading fails.


## Getting help

If something doesn't work, check the setting in `config.default.toml` and in
`heretic --help` first. For questions, the community channels are linked at the top
of the [README](/README.md). To report a bug, open an issue with the bug report
template, which asks for the model, your configuration file, the full error message
and your hardware.

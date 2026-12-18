# Reproducing DORA: plan, written before any run

Status when this was written: the code exists and is tested on synthetic data
and on eight real memes for two epochs on CPU. **No DORA result exists yet.**
Whatever the runs show is reported against what is fixed here.

## Why this is needed

Everything measured so far in this repository (`docs/variance-probe.md`,
`docs/knowledge-results.md`) used a small head on frozen CLIP and XGLM features.
That is not DORA. DORA fine-tunes XGLM; the head here does not. So none of those
numbers is comparable with the weighted F1 the BHM paper reports for DORA, and a
statement about DORA's limitations would have nothing under it. This reproduces
DORA so that the next experiment has a base to be measured against.

## What is reproduced

The BHM paper (ACL 2024, `2024.acl-long.454`) names its code at
`github.com/eftekhar-hossain/Bengali-Hateful-Memes`, folder `Deciphering-Hate@ACL`
(read at commit `305eaa1`, 2024-09-21). That repository has **no licence file**.
It was read and run for reference; **no code was copied**. `src/dora/` is written
from the paper's description and from what the script does.

Where the paper's text and the script differ, this follows the script, because
the script is what can be run and checked. Each row says where in the script it
is, and which test here pins it.

| Behaviour | Authors' script | Paper text | Pinned by |
| --- | --- | --- | --- |
| Image encoder | CLIP ViT-B/32 image tower, **frozen** (`architecture.py` 39-41) | §4.1: "We fine-tuned both the image and text encoders" | `test_image_encoder_is_frozen_and_text_encoder_trains` |
| Text encoder | XGLM-564M, fine-tuned, 50 tokens | same | - |
| Image side of the attention | one 512-d vector, projected to 1024 and **copied** to 50 slots (76) | "visual features" | `test_released_behaviour_image_is_one_vector_repeated` |
| Second attention branch | values come from the image; **cannot depend on the caption** (100-105) | VGAR and TGAR both carry cross-modal information | `test_released_behaviour_second_branch_cannot_see_the_caption` |
| Both branches | share one attention module (87, 100) | not stated | `test_both_branches_share_one_attention_module` |
| Pooling | mean over all 50 positions, padding included, no mask (113-116) | not stated | `test_released_behaviour_padding_is_averaged_in` |
| Classifier | 4096 -> 32 -> ReLU -> dropout 0.01 -> outputs -> **sigmoid**, also for four classes (61-67) | "dense layer, followed by a softmax" | `test_shapes` |
| Loss, task 1 | unweighted BCE on the sigmoid output (146) | cross-entropy | `test_task1_loss_is_unweighted_bce_...` |
| Loss, task 2 | class-weighted cross-entropy **on outputs that already went through a sigmoid** (141-143) | cross-entropy | `test_task2_loss_is_weighted_cross_entropy_...` |
| Optimiser | MADGRAD, lr 2e-5, weight decay 0 (155) | Appendix A: MADGRAD 2e-5 | `test_the_released_script_defaults_are_the_papers` |
| Schedule | linear decay sized per batch but **stepped once per epoch** (159-163, 254), so the rate stays within 0.07% of 2e-5 for task 1 | "a learning rate scheduler" | `--scheduler-step` |
| Model selection | best **validation accuracy**, strictly greater (249-251) | "validation set performance" | `test_the_earliest_of_equally_good_epochs_wins` |
| Image preprocessing | squash to 224 x 224, **ImageNet** mean and std (`dataset.py` 113-117) although CLIP has its own | not stated | `test_clip_constants_are_clips_not_imagenets`, `--normalisation` |
| Seeds | numpy only (`main.py`); torch is unseeded, so a rerun differs | no seed count | all seeds set here |
| Epochs | README default **1** | Appendix A: **20**, batch 4 | defaults here follow the paper |

Whether the second-branch and padding behaviours change accuracy has **not been
measured**. They are stated because they decide how the result can be described:
a number from this model is a number for the released script, which is not
quite the architecture the paper's text and Figure 2 draw. A model that follows
the text (patch tokens from CLIP's 50 positions, a real text-guided branch, a
mask) is a different experiment and is not part of this one.

## Deviations that cannot be avoided, and what each costs

- **CLIP comes from the Hugging Face export** (`openai/clip-vit-base-patch32`),
  not OpenAI's `clip` package. Same weights, different implementation: features
  agree to float rounding, not bit for bit.
- **The data is the Hugging Face mirror at a pinned revision** (`Eftekhar/BHM-...`,
  MIT), not the authors' Google Drive zip. The mirror's CSVs hold 7,109 memes and
  the paper says 7,148; the split sizes are in `README.md`. Not resolved.
- **Images are read with PIL**, not torchvision (CI does not install it). The
  arithmetic is the same. Images are converted to RGB first, which only matters
  for a file with an alpha channel or a palette, which the script would reject.
- **XGLM's tokenizer puts `</s>` first**, so a 50-token window keeps 49 caption
  tokens. Measured on the train split: median 25 tokens, 305 of 5,758 captions
  (5.3%) are longer than 50 and are cut.

## What will be run and reported

Task 1 and task 2, seeds 0-4, 20 epochs, the defaults of `scripts/train_dora.py`,
selected on validation accuracy. Reported, per task: mean and standard deviation
over the five seeds of **weighted F1** (the paper's measure) and macro F1, the
per-class table, and the test-set uncertainty from `scripts/uncertainty.py`.
Test is evaluated once per seed, with the checkpoint that scored best on
validation. Results go to `runs/bhm/<task>/dora/released/`; **any setting that
differs from the defaults changes the folder name** (`released+epochs=1`), so a
shortened or retuned run cannot be averaged in with the twenty-epoch seeds.

## The criterion, fixed now

The paper reports one run each for DORA: **task 1 weighted F1 0.718** (Table 3)
and **task 2 weighted F1 0.720, macro F1 0.45** (Tables 3 and 4). For each task
the reproduction is called **consistent** if the paper's weighted F1 lies within
the mean plus or minus two standard deviations of the five seeds, and **not
reproduced** otherwise, with the gap reported in both weighted and macro F1.

This is a coarse screen and is meant to be read as one. With five seeds the
standard deviation is itself uncertain, and the paper's number is a single run
on a test set of 711 (task 1) or 266 (task 2) memes whose own sampling noise is
not in the interval. "Consistent" does not establish that the paper's claim of
+4.8 and +5.2 over ALBEF holds: ALBEF is not run here.

## What this does not do

- It does not run ALBEF or any other baseline.
- It does not test the paper's ablations (VF, TF, VGAR, TGAR).
- It does not claim the paper's numbers are wrong. A gap would first have to
  survive the deviations above.

## Cost

Measured on the 4-core CPU of the cloud container: one XGLM-564M training step
at batch 4 and 50 tokens takes about 2.7 s, which makes one task-1 seed about 22
hours and five seeds about 110, so this is not run there. Optimiser state for
MADGRAD is three copies of the parameters, so training needs about 11.4 GB for
weights, gradients and state, plus activations: it fits a 16 GB GPU. **GPU speed
has not been measured.** Time a short run first
(`--limit 200 --epochs 1 --log-every 10` prints seconds per step and writes under
`smoke/`) before committing five seeds.

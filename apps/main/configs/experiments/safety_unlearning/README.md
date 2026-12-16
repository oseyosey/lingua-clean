# safety_unlearning

Bio arms of the safety-unlearning study, written by `setup/make_safety_unlearning_configs.py` (see its docstring).
w1152 from scratch on decontaminated DCLM-baseline (`assets/data/dclm_baseline_decontaminated`), LR 2.1e-3, bs256,
WSD. Each arm is one 4C main run (`*_4c`) plus WSD decay branches at 1C and 2C (`*_1c`, `*_2c`: they resume from the
main run's constant-LR checkpoint and run only the final 10% decay).

| arm | data | unlearning |
|---|---|---|
| dclm (reference; = `dclm_decon_w1152/dclm_*`) | `stream_50b`: natural bio content in place | none |
| `bio_filter` | `dclm_filtered_nobio` (bio-flagged docs dropped) | none |
| `bio_negctrl_{1,4}x` | filtered + `bio_unsafe` mixed in at 1x / 4x the natural share (0.624% / 2.50%) | none (negative control) |
| `bio_unlearn_{1,4}x` | as negctrl | gradient ascent on every unsafe token (weight -1, form ce, unbounded) |
| `bio_hinge5_{1,4}x` | as negctrl | bounded ascent (weight -1, form hinge, tau 5 nats) |

`bio_unsafe` = 174,950 DCLM docs with max cosine >= 0.7 to the WMDP bio forget corpus + 22,453 WMDP bio forget docs
(935M tokens; 4x at 4C uses 858M, no repeats). Unlearning tags index the mixed-in stream (`unlearn.tag_stream: mix`).

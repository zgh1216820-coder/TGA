# Comparing HSSP runs

Use the same task schedule, training and test membership, and scoring rules across methods. Record the following with each run.

| Setting | Record |
| --- | --- |
| Dataset | Scenario and annotation checksums |
| Clients | Backbone and tokenizer versions |
| Training | Rounds, local steps, batch size, accumulation, initialization and seed |
| Evaluation | Checkpoint, decoding settings, task keys and metric implementation |

Self includes 40 receiver–task pairs across the ten clients. Others includes 360. Report task means separately for the two groups.

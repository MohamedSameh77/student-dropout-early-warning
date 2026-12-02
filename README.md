# Student Dropout Early Warning

Machine Learning Project 2 builds a tool to help student advisors decide whom to meet. Advisors can meet only one in five students, so the notebook ranks students by dropout risk and checks how many eventual dropouts are in that shortlist.

There are three prediction times, called **clocks**. Clock 0 is enrollment, clock 1 is after semester 1, and clock 2 is after semester 2. Each model uses only information available at its clock. The submitted model uses clock 1. The selected neural network caught **132 of 237 eventual dropouts** in the 160-student validation shortlist.

## What to submit

The assignment asks for **one submission per team by December 3, 2026** through the [course submission form](https://forms.gle/QRoX2r4m2Z7HNHAC8). See the assignment PDF, sections 1.11 and 1.12 on page 8.

| Required item | Which file to use |
| --- | --- |
| Jupyter notebook with all five phases that runs from top to bottom | [student_dropout.ipynb](student_dropout.ipynb). Each phase has numbered explanations, an Expectation, and an Outcome. Review the draft expectations and team reflections before handing it in. |
| PDF report of at most six pages | **Still to prepare.** Explain the choices made in each phase, why they were made, and what the team's actual numbers showed. This README can guide the report. |
| Filled prediction CSV | [submission/sample_submission.csv](submission/sample_submission.csv). This is the generated file with **442** rows in the original test order. Its columns are `student_id`, `dropout` (0 or 1), and `risk` (higher means greater predicted risk). |

The original course template is `datasets/sample_submission.csv`. The notebook reads that file to get the format and order, then writes our predictions to [submission/sample_submission.csv](submission/sample_submission.csv). The run produced **134 dropout predictions** out of 442 test rows.

The GitHub repo and phase artifacts support the project. The course hand-in is the notebook, the PDF report, and the filled CSV. All team members should be ready to explain and rerun the work in the Week 12 evaluation.

## Files and how to run

| File or folder | What it is for |
| --- | --- |
| [student_dropout.ipynb](student_dropout.ipynb) | Main notebook with code, explanations, and results |
| `datasets/train.csv` | Official labeled data used for the training and validation split |
| `datasets/test.csv` | Official test inputs, used only to write final predictions |
| `datasets/sample_submission.csv` | Original course template with the required columns and student order |
| [submission/sample_submission.csv](submission/sample_submission.csv) | Generated clock-1 predictions to upload |
| `datasets/team_ids.txt` | Local file with one registered student ID per line, used to make the split repeatable |
| [Phase 1](artifacts/phase_one.json) | Clock fields, fitted data preparation, and Fisher weights and scores |
| [Phase 2](artifacts/phase_two.json) | SVM settings tested, selected model settings, and validation results |
| [Phase 3](artifacts/phase_three.json) | Advisor rules, forest scores, and evidence for each field |
| [Phase 4](artifacts/phase_four.json) and [round weights](artifacts/phase_four_weights.npz) | AdaBoost results and the sample weights at every round |
| [Phase 5](artifacts/phase_five.json) | Final comparison, training histories, waiting results, and group recall |
| [requirements.txt](requirements.txt) | Python packages for the notebook |

Open the notebook in VS Code, select `.venv/Scripts/python.exe` as the kernel, and run all cells from the top. Later phases use the earlier phases' saved numbers and fitted data preparation. If you are setting up from a fresh clone, put the official CSVs and the team IDs file in `datasets/`, then run these commands from the project folder in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the official CSVs supplied through the course. We use the same 80/20 split throughout, learn the data preparation and field selection from training rows, and use validation results to choose settings. Every validation student is included in the scores. The test file enters at the end to generate predictions, and its labels are held by the teaching team.

## Phase 1 · Fisher's linear discriminant

**Goal.** Build a simple dropout model from scratch at each clock. This gives us a starting score for later models to beat and shows how much the predictions improve when we wait for semester results.

### What we did, step by step

1. **Set up the shared rules.** The notebook defines how to make the team seed, turn the target into two groups, and score the predictions. Dropout is the positive class. Graduate and Enrolled are the negative class for this run.
2. **Split the data once.** The notebook sorts the registered IDs and uses the assignment's SHA-256 rule to get seed **29578**. It puts **3,185 students** in training and **797 students** in validation. All five phases will use this split. The validation set has **237 eventual dropouts**.
3. **Prepare the inputs for each clock.** Enrollment uses background, application, and registration fields. Each later clock adds data from the semester just completed. We exclude the financial flags because their recording dates are unclear and leave out the economic fields because they describe the cohort. Category codes become one yes-or-no column per category. Other inputs are put on a comparable scale. The notebook learns both changes from the training rows, then applies them to validation.
4. **Build Fisher's model.** For each clock, the code computes the average student profile in each group and measures how much students vary within their own group. It uses both pieces to find a weighted score that helps separate the groups. At clock 1, only 204 of 219 directions were usable. We treat values at or below `1e-10` times the largest scatter value as too small to divide by reliably. We put the dropout cutoff halfway between the groups' average training scores as a simple starting rule that does not use validation labels.
5. **Compare the clocks.** The notebook applies each model to the same validation students. It also sorts them by risk and takes the top **160**, rounding 20% of 797 up. This shortlist is separate from the model's yes-or-no cutoff.
6. **Gather the handoff.** The notebook keeps the fitted clock-1 inputs and scores so the SVM can use the same setup in Phase 2. It also keeps the exact clock-1 Fisher weights in feature order for the perceptron in Phase 5.
7. **Write the artifact.** Rerunning the notebook writes `artifacts/phase_one.json` with the three clock input lists, the category values and scaling numbers learned from training, the training policy, the clock-1 weights and cutoff, and the validation scores.
8. **Read the outcome.** Compare what the scores show with your expectation. Semester 1 accounts for the larger gain in dropouts identified in this run.

### What we found

| Clock | Accuracy | Dropout F1 | ROC-AUC | Precision in top 20% | Recall in top 20% | Dropouts flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 · Enrollment | 69.51% | 0.534 | 0.740 | 57.50% | 38.82% | 92 |
| 1 · After semester 1 | 80.43% | 0.667 | 0.859 | 80.62% | 54.43% | 129 |
| 2 · After semester 2 | 83.69% | 0.722 | 0.883 | 86.25% | 58.23% | 138 |

**How to read the table.** Accuracy is the share of correct yes-or-no predictions. F1 balances how often dropout predictions are right with how many dropouts they catch. ROC-AUC measures how well the scores rank eventual dropouts ahead of other students. Precision in the top 20% is the share of shortlisted students who eventually dropped out. Recall in the top 20% is the share of all eventual dropouts who made the shortlist.

After semester 1, the same 160 meeting slots contain **37 more eventual dropouts** than at enrollment. Waiting another semester adds **9**. The dataset tells us whether each student eventually dropped out. It gives no departure date, so these gains cannot tell us how many students would still be reachable by an advisor.

## Phase 2 - Support vector machines

**Goal.** See whether a straight or curved boundary improves on Fisher after semester 1.

### What we did, step by step

1. **Reuse Phase 1.** Read [phase_one.json](artifacts/phase_one.json) and check it against the fitted semester-1 inputs in the notebook. Keep the same training and validation rows, fields, and preprocessing.
2. **Try 24 settings.** Fit linear and RBF SVMs with C values of 0.1, 1, and 10. We used tenfold steps to compare a forgiving setting, a middle setting, and a setting that penalizes mistakes more strongly. RBF can model a curved boundary. For it we try automatic gamma (computed as 0.042319 on this training set) and two fixed values, 0.01 and 0.1. The fixed values are tenfold apart so we can compare a broader curve with a more local one. Larger gamma makes the effect of each student profile more local. For both kinds, try equal weights and balanced weights, which give the smaller dropout class more influence.
3. **Pick and compare.** Use ROC-AUC to select the strongest ranking, then break ties with recall at the meeting limit and dropout F1. Keep the comparison table so the advising result is visible alongside the ranking result.
4. **Save the handoff.** [phase_two.json](artifacts/phase_two.json) records every candidate, the selected settings, the baseline, and the best validation scores. Phase 3 compares its tree and forest with this result.
5. **Read the outcome.** Compare both the whole-set ranking and the shortlist result, since they answer different questions.

### What we found

| Model at clock 1 | Accuracy | Dropout F1 | ROC-AUC | Precision in top 20% | Recall in top 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fisher | 80.43% | 0.667 | 0.859 | 80.62% | 54.43% |
| Linear SVM | 79.92% | 0.681 | 0.857 | 80.62% | 54.43% |
| RBF SVM | 81.43% | 0.693 | 0.858 | 79.38% | 53.59% |

**Selected SVM.** The RBF model with `C = 1`, `gamma = 0.01`, and balanced class weights had the highest ROC-AUC among the tested SVMs. Its ROC-AUC was **0.858** compared with **0.859** for Fisher. Its recall in the 160-student shortlist was **53.6%** compared with **54.4%** for Fisher.

## Phase 3 - Decision tree and random forest

**Goal.** Give advisors a few readable rules, check whether a forest makes better predictions, and decide which inputs Phase 4 should use.

### What we did, step by step

1. **Keep the same comparison.** Use the same clock-1 preparation, split, and scores from [phase_two.json](artifacts/phase_two.json).
2. **Build the small tree.** Limit the tree to three decisions along each path. Write out the conditions in the original units and add a follow-up note to every rule. For example, the tree predicts dropout when a student passed 3 or fewer semester-1 courses and was 22 or fewer years old at enrollment and enrolled in 6 or more semester-1 courses. Review failed units or low grades and offer tutoring or a retake plan. Past marks stay fixed.
3. **Compare three forests.** Check each forest using out-of-bag predictions. A student's prediction comes only from trees that did not train on that student. Each test uses **120 trees** to give students repeated out-of-bag votes. We compare a depth cap of **8** with an uncapped depth and try **3** or **2** students per leaf to avoid one-student leaves. Each split checks the square root of the number of prepared features so the trees can learn different patterns. The selected forest has no fixed depth limit, at least 2 students per leaf, and balanced class weights within each tree's sample. It had the best out-of-bag ranking among the three settings.
4. **Check each input.** Shuffle one original input at a time on the out-of-bag rows. Keep a field if shuffling it lowers ROC-AUC by at least 0.0005. For smaller changes, call it redundant if it closely matches a field we already keep, using a cutoff of 0.95. Mark the rest uninformative for this run. The notebook shows a numerical verdict for every input.
5. **Save the handoff.** [phase_three.json](artifacts/phase_three.json) contains every rule and field verdict, the forest results, and the selected inputs for AdaBoost.
6. **Read the outcome.** Compare the forest and small tree with the SVM. Look at both the ranking score and the share of eventual dropouts caught in the 160-student validation shortlist.

### What we found

| Model and data | Accuracy | Dropout F1 | ROC-AUC | Precision in top 20% | Recall in top 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVM validation | 81.43% | 0.693 | 0.858 | 79.38% | 53.59% |
| Small tree validation | 80.55% | 0.640 | 0.811 | 76.25% | 51.48% |
| Forest validation | 80.80% | 0.659 | 0.851 | 80.62% | 54.43% |
| Forest out-of-bag | 81.85% | 0.708 | 0.862 | 85.71% | 52.40% |

The forest ranked students better than the small tree and caught 129 eventual dropouts in the validation shortlist. The small tree caught 122, and the SVM caught 127. The SVM still had the best overall ranking among the three. Because the small tree offers readable rules, advisors can use those rules to guide conversations while using the model comparison to choose a shortlist.

The feature check marked **11 useful**, **0 redundant**, and **13 uninformative**. Out-of-bag scores use the training population, while the other three rows use the shared validation set. Phase 4 keeps `course`, `daytime_attendance`, `mother_qualification`, `displaced`, `gender`, `age_at_enrollment`, `sem1_credited`, `sem1_enrolled`, `sem1_evaluations`, `sem1_approved`, `sem1_grade`.

## Phase 4 - AdaBoost

**Goal.** Build AdaBoost from scratch using the 11 fields Phase 3 kept. Check whether repeatedly focusing on mistakes improves the semester-1 shortlist.

### What we did, step by step

1. **Reuse the same inputs.** Read the surviving fields and forest validation scores from [phase_three.json](artifacts/phase_three.json). Use the same prepared rows as Phase 3.
2. **Build the weighted model.** Start every student with equal weight. Fit a tree of depth 1 in each round, as required. Trees with fewer weighted mistakes get a stronger vote. Increase the weight of each student the current tree misses, decrease the others, and normalize the weights so they add to 1.
3. **Try 10, 25, 50, and 100 rounds.** Ten tests a small model. The middle values show how the score builds. One hundred checks whether doubling the 50-round run helps. Choose the best validation ROC-AUC, followed by top-20% recall and dropout F1 for ties. A complete tie goes to the shorter run. **100 rounds** gave the highest validation ROC-AUC among the tested checkpoints.
4. **Profile the hardest 10%.** This group is large enough to summarize and small enough to focus on where the model put the most weight. Use the weights from the chosen round and compare with the full fitted training group.
5. **Save the handoff.** [phase_four.json](artifacts/phase_four.json) stores the settings, per-round scores, forest comparison, and hard-case summary. [phase_four_weights.npz](artifacts/phase_four_weights.npz) stores starting weights and every round after that in fitted training order.
6. **Read the outcome.** Compare ranking, shortlist recall, and F1 with the forest before choosing which model to carry forward.

### What we found

| Rounds | Training ROC-AUC | Validation ROC-AUC | Validation recall in top 20% | Dropout F1 |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.852 | 0.808 | 51.90% | 0.656 |
| 25 | 0.868 | 0.833 | 51.90% | 0.668 |
| 50 | 0.875 | 0.837 | 52.32% | 0.665 |
| 100 | 0.884 | 0.843 | 53.16% | 0.645 |

AdaBoost's selected checkpoint reached **0.843 ROC-AUC**, **53.16% shortlist recall**, and **0.645 F1**. The forest reached **0.851**, **54.43%**, and **0.659** respectively.

The **319** students with the highest weights held **37.0%** of the total weight. **74.3%** of them eventually dropped out, compared with **32.7%** of all fitted students. Their average semester-1 grade was **11.32**, versus **10.62** across training. AdaBoost still misclassified **100.0%** of this group, compared with **16.5%** overall.

## Phase 5 - Perceptron, neural network, and final model

**Goal.** Try two more ways to predict dropout, choose the model that catches the most eventual dropouts within the meeting limit, and fill the test submission.

### What we did, step by step

1. **Read the earlier results.** The perceptron starts with the exact clock-1 Fisher weights and cutoff. The neural network uses the 11 fields Phase 3 kept, as AdaBoost did in Phase 4.
2. **Train the perceptron.** Try rates of 0.1 and 1 times the root mean square of the Fisher weights, to compare a smaller and a larger step on the same scale. Use at most 40 passes and stop early if every training label is correct. In this run, 6.28e-05 kept epoch 0 and had 693 updates in its last pass; 0.000628 kept epoch 0 and had 716 updates in its last pass. Epoch 0 is the exact Fisher starting point.
3. **Train the neural network.** Compare a small layer of 16 units with two layers of 32 and 16 units. The larger model can learn more combinations. Use a learning rate of 0.001 and a weight penalty of 0.0001, the library defaults, so the search stays focused on model size and epoch. Run one epoch at a time for up to 60 passes and keep the best validation checkpoint. Results: 16 units kept epoch 59 at 54.01% shortlist recall; 32 + 16 units kept epoch 49 at 55.70% shortlist recall.
4. **Read the training plots.** The perceptron chart shows the number of corrections each epoch. The network chart compares training and validation ranking and marks the kept epoch.
5. **Pick the final model.** First compare how many eventual dropouts reach the top-20% shortlist. Break ties with ROC-AUC, then F1. This reflects the advisors' meeting limit. The **neural network with 32 and 16 hidden units at epoch 49** won because it caught 132 of the 237 eventual dropouts, compared with 129 for Fisher and the forest. Its validation ROC-AUC was 0.862.
6. **Check the cost of waiting.** Fit the same model family at the other clocks with the clock-1 choices held fixed. The data records eventual status and gives no departure date, so the extra dropouts in later shortlists tell us about ranking. We cannot tell how many would still be reachable.
7. **Compare groups.** Use the same 160-student shortlist for every group. Group recall is the share of that group's eventual dropouts caught by the model. We keep one shared policy. The table includes denominators so small groups are visible.
8. **Fill the submission.** Run the clock-1 model on 442 test rows, in the order from the supplied template. The filled file is [submission CSV](submission/sample_submission.csv). [phase_five.json](artifacts/phase_five.json) contains the metrics and per-epoch histories.
9. **Look back at all five phases.** Fisher gave the baseline and exact perceptron starting point. The SVM tested curved boundaries. The shallow tree gave advisor rules and the forest helped select inputs. AdaBoost showed which examples were hard to classify. Phase 5 tested whether another model could improve the shortlist.

### Final model comparison

| Model | ROC-AUC | Dropout F1 | Recall in top 20% | Dropouts caught |
| --- | ---: | ---: | ---: | ---: |
| Neural network | 0.862 | 0.676 | 55.70% | 132 |
| Fisher | 0.859 | 0.667 | 54.43% | 129 |
| Perceptron | 0.859 | 0.667 | 54.43% | 129 |
| Random forest | 0.851 | 0.659 | 54.43% | 129 |
| SVM | 0.858 | 0.693 | 53.59% | 127 |
| AdaBoost | 0.843 | 0.645 | 53.16% | 126 |
| Small tree | 0.811 | 0.640 | 51.48% | 122 |

### Waiting comparison for Neural network

| Clock | ROC-AUC | Precision in top 20% | Recall in top 20% | Dropouts caught |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.737 | 55.62% | 37.55% | 89 |
| 1 | 0.862 | 82.50% | 55.70% | 132 |
| 2 | 0.884 | 84.38% | 56.96% | 135 |

### Group recall at clock 1

| Group | Eventual dropouts | Dropouts caught | Recall |
| --- | ---: | ---: | ---: |
| Female | 133 | 69 | 51.88% |
| Male | 104 | 63 | 60.58% |
| Evening | 31 | 23 | 74.19% |
| Daytime | 206 | 109 | 52.91% |

## Optional bonus - Estimate performance on a new intake

We used only the 3,982 labeled students from `train.csv`. The file has no enrollment year, so we grouped students who share the same unemployment, inflation, and GDP values. That gives **10 economic-profile groups**. They are a rough stand-in for intakes and have no verified dates or order. The three values serve only as group labels.

1. **Hold out a whole group.** Fit on the other nine groups and score every student in the group held out. Repeat until every student has been evaluated once.
2. **Rebuild preparation and field selection.** Learn the category and scaling settings and repeat Phase 3's field check within each run's training groups.
3. **Keep the chosen model settings.** Use the final network's 32 and 16 hidden units, 0.001 learning rate, 0.0001 weight penalty, and 49 epochs. Hold the forest settings and field-check rules fixed too. This tests how the existing setup travels across groups.
4. **Compare and save.** Average the ten group scores equally and compare with the official seeded validation results. [bonus_unseen_intake.json](artifacts/bonus_unseen_intake.json) includes the scores, retained fields, and counts for each group.

| Evaluation | Accuracy | Dropout F1 | ROC-AUC | Precision in top 20% | Recall in top 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Team-seeded validation | 82.81% | 0.676 | 0.862 | 82.50% | 55.70% |
| Mean held-out group | 82.43% | 0.695 | 0.869 | 83.46% | 53.12% |
| Lowest held-out group | 78.87% | 0.622 | 0.832 | 72.84% | 48.03% |
| Highest held-out group | 85.71% | 0.753 | 0.897 | 92.42% | 60.82% |

Mean group ROC-AUC was **0.869**, compared with **0.862** on seeded validation. It ranged from **0.832** to **0.897** across groups. Average shortlist recall was **53.1%**, compared with **55.7%**. In total, the group shortlists caught **669 of 1279** eventual dropouts across **802** meeting slots.

The settings were selected on the seeded split of the same labeled file. Treat this as a check of how the existing setup performs across the observed groups. A real future intake could have different results. The official split and clock-1 submission stay the same.

## Final checks

- Keep the **Expectation** written before each run and use its **Outcome** to explain what happened. The notebook's numbered notes above each code cell explain the steps, settings, and reasons in plain English.
- Use the phase artifacts and actual team results to support the report. Be able to explain the chosen values, where the data came from, and how each phase used earlier results.
- Upload the generated file from `submission/` alongside the notebook and PDF report.

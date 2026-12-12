<p align="center">
  <a href="https://www.kaggle.com/competitions/rsna-knee-abnormality-detection"><img src="images/cover.png" width="559" alt="Side view of a knee on MRI, the competition's cover image"></a>
  <br><sub>Image: competition page, RSNA / Kaggle</sub>
</p>

# Learning to read knee MRIs from radiologists' reports

*Our entry to the [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) competition on Kaggle, 2026*

When radiologists look at a knee MRI, they write down what they see: a torn ligament, worn cartilage, too much fluid in the joint. We had 4,407 knees to learn from, but only 58 came with a clean list of what was wrong. For the rest, all we had was the scan and the radiologist's report, in one of nine languages.

So we let the reports do the teaching. Language models read every report and scored it for 12 findings. An image model then learned to reach the same scores by looking at the scan alone, because the knees it would be tested on came with no report at all.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/idea-dark.svg">
  <img src="images/idea-light.svg" width="100%" alt="During training, two language models read the radiologist's report and score 12 findings. An image model looks at the MRI scan and learns to agree with them. On a test knee there is no report, so only the image model is left.">
</picture>

## Reading the reports

The simplest approach is to search the reports for keywords, so we tried it on the 58 labelled knees.

Half of its ACL alarms were false. "The ACL is intact" mentions the ACL too, and 92% of the reports contain wording like "no tear", "intact" or "normal". It also missed all 26 cases of osteoarthritis on the inner and outer sides of the knee. Radiologists describe worn cartilage and bone spurs, and hardly ever name the condition.

We needed something that reads the whole sentence. So we asked Gemma 2, an open language model, one yes/no question per finding. Instead of taking its answer, we measured how strongly it leaned towards "yes", so that its hesitation wasn't lost.

On the 58 labelled knees, Gemma's scores reached an AUC of 0.880. Averaging them with the scores of a second model, GPT-5.6 Luna, brought that to 0.894.

> **About the scores.** Every score on this page is an AUC, averaged over the 12 findings. Take a knee that has the finding and one that doesn't: the AUC is how often the model ranks the first above the second. 0.5 is a coin flip, 1.0 is perfect.

## Looking at the scans

A knee MRI comes as 3 to 14 series of slices, taken from the side, the front or above, each with its own contrast. The files turned out to be messier than we expected. In the 400 knees we checked, more than a third of the series had their slices numbered back to front, and about half of the knees weren't marked as left or right.

The missing side is a real problem. Several findings are about the inner or the outer part of the knee, and those swap places between a left knee and a right one. We worked out the side from the knee's position in the scanner, put the slices back in their real order, and flipped the right knees to match the left ones. About 2% gave us no clue, and stayed as they were.

After that, a ResNet50 looks at each slice along with its two neighbours. An attention layer works out which slices matter, and a small transformer combines the different views into 12 scores.

## What we found

### The starting point mattered more than the tuning

Like most image models, ours didn't start from zero. Its first weights came from ImageNet, a huge collection of everyday photos: dogs, cars, coffee mugs. We spent five days trying to improve on that, with longer training, sharper images, other network sizes and other learning rates. Nothing got a single model past 0.869.

Then we swapped the starting weights for ones learned from 1.35 million CT, MRI and ultrasound images, called [RadImageNet](https://github.com/BMEII-AI/RadImageNet). Same network, same knees, same training. The score went from 0.867 to 0.884, and to 0.886 when we ran it again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/ideas-dark.svg">
  <img src="images/ideas-light.svg" width="100%" alt="What we tried, in order. Eleven experiments starting from ImageNet score between 0.839 and 0.869. Two runs starting from RadImageNet score 0.884 and 0.886.">
</picture>

<sub>Not shown: runs cut short by our time limit, runs trained on other labels (this score can't compare those fairly), and ConvNeXt and EfficientNet, which were too slow in our setup.</sub>

The help went where it was needed. The four findings our first models were worst at are the four that gained the most, with tears of the lateral meniscus in front. Those they already handled well, like effusion and Baker's cysts, hardly moved.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/findings-dark.svg">
  <img src="images/findings-light.svg" width="100%" alt="Change in score for each finding after switching to medical starting weights. Lateral meniscus tears gain the most, from 0.792 to 0.867. Effusion, Baker's cyst and synovitis barely change.">
</picture>

### A hesitant teacher is worth more than a certain one

When we rounded the language model's scores to a plain yes or no, the image model got worse by 0.026. A score of 0.6 tells it something that a flat "yes" doesn't.

### Better labels helped, after a test that said they wouldn't

Once the averaged Gemma and Luna scores were ready, we tried them on our ImageNet model. The score on the 58 knees didn't improve, so we dropped the idea. A week later we gave them a second chance, with the RadImageNet model this time, and let the leaderboard decide. They gave us our best result.

### Small gains at home rarely survived outside

Adding DINOv2 models to the mix gained 0.005 on our own knees, then 0.001 and 0.002 on the two leaderboards. Averaging several passes over each scan looked just as good on the 58 knees, then gave nothing and 0.001. The switch to RadImageNet gained 0.022 at home, and at least as much on both leaderboards.

## How it scored

Kaggle scores every submission twice, on two separate groups of hidden knees. The public score shows up during the competition. The private one stays secret until the end and decides the ranking.

| Submission | Public | Private |
|---|---|---|
| Our first model | 0.877 | 0.872 |
| Five models like it, averaged | 0.901 | 0.885 |
| The same, with several passes over each scan | 0.901 | 0.886 |
| Five models starting from RadImageNet | 0.924 | 0.911 |
| The same, plus six DINOv2 models | 0.925 | 0.913 |
| **Five RadImageNet models, four of them on the better labels** | **0.928** | **0.915** |

Our best entry finished 3,827th out of 6,299 teams. The median team scored 0.925 and the best ones 0.960.

## What we'd do differently

**Open the public notebooks first.** That is where we learned about RadImageNet, thanks to [maverick_ss_26](https://www.kaggle.com/code/maverickss26/rsna-knee-0942-restructured) and [Mattia Angeli](https://www.kaggle.com/code/mattiaangeli/bend-the-knee-to-dinov3-ensembled). We opened their notebooks on our fifth day of tuning. It should have been the first.

**Know what each yardstick can see.** The 58 labelled knees are the truth, but there are so few of them that luck alone can move the score by 0.01. The other 4,349 give a steady score, but they are graded against a language model's answers. We mistook luck for progress more than once.

**Keep going until the end.** We stopped 24 days before the deadline, with three ideas still waiting: retraining the fifth model on the better labels, adding DINOv2 to the final mix, and having a stronger language model read the reports.

## Look around

| | |
|---|---|
| [`notebooks/`](notebooks) | The whole path in 12 steps, from opening the reports to the submission. Each one begins with what it does and what came out of it. |
| [`src/`](src) | The three scripts behind them. The 12 questions we asked about every report are in [`extract_labels_gemma.py`](src/extract_labels_gemma.py). |
| [`kaggle/`](kaggle) | The exact Kaggle runs behind our best score, if you'd like to repeat them. |

The scans, the reports and the labels belong to the competition, so they aren't here. You can get them from Kaggle by accepting the competition's rules.

## Thanks

To RSNA and Kaggle for the competition, to the radiologists whose reports did the teaching, to the people behind RadImageNet, Gemma and DINOv2, and to [shigechan](https://www.kaggle.com/datasets/shigechan/radimagenet-resnet50-official), whose copy of the RadImageNet weights we used.

Did you take part too, or spot something we missed? [Open an issue](https://github.com/BoualamHamza/rsna-knee-abnormality-detection/issues), we'd love to hear about it.

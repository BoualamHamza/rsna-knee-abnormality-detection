# The Kaggle recipe

These are the 16 Kaggle runs behind our best submission, in the order they ran. Each file says which notebook to launch, on what hardware, with which inputs and settings.

| Runs | What they do | Where |
|---|---|---|
| 01 | Look at the reports | CPU |
| 02–06 | Read them with Gemma 2 and soften its scores | GPU for 02 to 04 |
| 07 | Read them again with GPT-5.6 Luna and average the two | CPU, needs an OpenRouter key |
| 08–11 | Prepare the scans, in four parts | CPU |
| 12 | Split the knees into five groups | CPU |
| 13–15 | Train the models | GPU |
| 16 | Score the test knees | GPU |

To repeat them:

1. Accept the [competition rules](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) on Kaggle, which gives you access to the data.
2. Install the Kaggle command line tool and log in.
3. Replace `hamzabm23` with your own username in the `.json` files.
4. Launch them one after the other, each time waiting for the previous one to finish:

```bash
kaggle/push.sh 01-explore-reports
```

Run 15 trains two models, and the submission uses only the second. We were nearly out of GPU time that week, so the fifth model was never retrained on the averaged labels and learned from Gemma's alone.

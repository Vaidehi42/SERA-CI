# RAVDESS evaluation of C:\Users\Vaidehi\.cache\modelscope\models\iic--emotion2vec_plus_base\snapshots\master

Run on 2026-12-17. Files evaluated: 140 (limit per emotion: 20, seed 0).

Caveat: acted emotion, studio recordings, North-American English. Not representative of Hindi/Marathi, Indian accents or phone-quality calls.

## Per-emotion recall (true emotion -> how often predicted correctly)

| Emotion | Files | Correct | Recall |
|---|---|---|---|
| neutral | 20 | 19 | 95.0% |
| happy | 20 | 18 | 90.0% |
| sad | 20 | 20 | 100.0% |
| angry | 20 | 20 | 100.0% |
| fearful | 20 | 16 | 80.0% |
| disgusted | 20 | 20 | 100.0% |
| surprised | 20 | 19 | 95.0% |

Overall accuracy: 94.3% | Balanced accuracy (mean recall): 94.3%

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | ang | dis | fea | hap | neu | oth | sad | sur | unk |
|---|---|---|---|---|---|---|---|---|---|
| neutral | 0 | 0 | 0 | 0 | 19 | 0 | 1 | 0 | 0 |
| happy | 0 | 0 | 0 | 18 | 0 | 0 | 1 | 1 | 0 |
| sad | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 0 |
| angry | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fearful | 1 | 0 | 16 | 1 | 1 | 0 | 1 | 0 | 0 |
| disgusted | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| surprised | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 19 | 0 |

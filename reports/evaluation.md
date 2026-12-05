# LLM vs. human labels: evaluation

## Category

- Labeled reviews: **35**
- Accuracy: **91.4%**
- Cohen's kappa: **0.86** (agreement beyond chance)

### Per-class precision / recall

```
                 precision    recall  f1-score   support

            bug       1.00      1.00      1.00         1
feature_request       1.00      0.80      0.89         5
      complaint       0.78      0.88      0.82         8
         praise       0.95      0.95      0.95        20
          other       1.00      1.00      1.00         1

       accuracy                           0.91        35
      macro avg       0.95      0.93      0.93        35
   weighted avg       0.92      0.91      0.92        35
```

### Confusion matrix (rows = human, columns = LLM)

|                       |   llm:bug |   llm:feature_request |   llm:complaint |   llm:praise |   llm:other |
|:----------------------|----------:|----------------------:|----------------:|-------------:|------------:|
| human:bug             |         1 |                     0 |               0 |            0 |           0 |
| human:feature_request |         0 |                     4 |               1 |            0 |           0 |
| human:complaint       |         0 |                     0 |               7 |            1 |           0 |
| human:praise          |         0 |                     0 |               1 |           19 |           0 |
| human:other           |         0 |                     0 |               0 |            0 |           1 |

### Disagreements (3)

- **Critical Strike [en]** human=`complaint` llm=`praise`: "fun game, I play a few different fps games and this is on the list. you cannot run, so it dies feel a bit slower than other similar games. Over all a pretty fun game." (LLM summary: User enjoys the game despite feeling slower due to the inability to run.)
- **Brawl Stars [tr]** human=`praise` llm=`complaint`: "çok güzel oyun ama hiç istediğim karakterler çıkmıyor he birde bi itirafım var ben kaybedince veya bizim takıma kötü oynuyorsunuz işareti yapanları şikayet ediyom🤭" (LLM summary: The user complains about never getting desired characters from drops.)
- **Critical Strike [tr]** human=`feature_request` llm=`complaint`: "oyun çok güzel herkese tavsiye ederim ama sadece karakterler biraz yavaş haraket ediyor ondan başka bir sıkıntısı yok tavsiye ederim" (LLM summary: User recommends the game but notes that character movement feels a bit slow.)

## Sentiment

- Labeled reviews: **35**
- Accuracy: **91.4%**
- Cohen's kappa: **0.83** (agreement beyond chance)

### Per-class precision / recall

```
              precision    recall  f1-score   support

    positive       0.96      0.96      0.96        23
     neutral       0.80      0.67      0.73         6
    negative       0.86      1.00      0.92         6

    accuracy                           0.91        35
   macro avg       0.87      0.87      0.87        35
weighted avg       0.91      0.91      0.91        35
```

### Confusion matrix (rows = human, columns = LLM)

|                |   llm:positive |   llm:neutral |   llm:negative |
|:---------------|---------------:|--------------:|---------------:|
| human:positive |             22 |             1 |              0 |
| human:neutral  |              1 |             4 |              1 |
| human:negative |              0 |             0 |              6 |

### Disagreements (3)

- **Royal Match [tr]** human=`neutral` llm=`negative`: "güzel oyun ama sürekli para istemek için geçirtmiyor bölümleri" (LLM summary: User notes the game is nice but prevents level completion to constantly demand money.)
- **Brawl Stars [tr]** human=`positive` llm=`neutral`: "çok güzel oyun ama hiç istediğim karakterler çıkmıyor he birde bi itirafım var ben kaybedince veya bizim takıma kötü oynuyorsunuz işareti yapanları şikayet ediyom🤭" (LLM summary: The user complains about never getting desired characters from drops.)
- **Royal Match [tr]** human=`neutral` llm=`positive`: "oyuna altın ve özel güçleri paylaşıma gelsin" (LLM summary: Requests the ability to share gold and power-ups in the game.)

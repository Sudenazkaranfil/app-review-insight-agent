# LLM vs. human labels: evaluation

## Category

- Labeled reviews: **50**
- Accuracy: **92.0%**
- Cohen's kappa: **0.87** (agreement beyond chance)

### Per-class precision / recall

```
                 precision    recall  f1-score   support

            bug       1.00      1.00      1.00         4
feature_request       0.80      0.80      0.80         5
      complaint       0.85      0.85      0.85        13
         praise       0.96      0.96      0.96        27
          other       1.00      1.00      1.00         1

       accuracy                           0.92        50
      macro avg       0.92      0.92      0.92        50
   weighted avg       0.92      0.92      0.92        50
```

### Confusion matrix (rows = human, columns = LLM)

|                       |   llm:bug |   llm:feature_request |   llm:complaint |   llm:praise |   llm:other |
|:----------------------|----------:|----------------------:|----------------:|-------------:|------------:|
| human:bug             |         4 |                     0 |               0 |            0 |           0 |
| human:feature_request |         0 |                     4 |               1 |            0 |           0 |
| human:complaint       |         0 |                     1 |              11 |            1 |           0 |
| human:praise          |         0 |                     0 |               1 |           26 |           0 |
| human:other           |         0 |                     0 |               0 |            0 |           1 |

### Disagreements (4)

- **Critical Strike [en]** human=`complaint` llm=`praise`: "fun game, I play a few different fps games and this is on the list. you cannot run, so it dies feel a bit slower than other similar games. Over all a pretty fun game." (LLM summary: User enjoys the game despite feeling slower due to the inability to run.)
- **Brawl Stars [tr]** human=`complaint` llm=`feature_request`: "nerf edgar pls nerf grif pls nerf kit pls bro brawl Stars = fart 💩💩💩💩" (LLM summary: User requests nerfs for Edgar, Griff, and Kit, insulting the game.)
- **Brawl Stars [tr]** human=`praise` llm=`complaint`: "çok güzel oyun ama hiç istediğim karakterler çıkmıyor he birde bi itirafım var ben kaybedince veya bizim takıma kötü oynuyorsunuz işareti yapanları şikayet ediyom🤭" (LLM summary: The user complains about never getting desired characters from drops.)
- **Critical Strike [tr]** human=`feature_request` llm=`complaint`: "oyun çok güzel herkese tavsiye ederim ama sadece karakterler biraz yavaş haraket ediyor ondan başka bir sıkıntısı yok tavsiye ederim" (LLM summary: User recommends the game but notes that character movement feels a bit slow.)

## Sentiment

- Labeled reviews: **50**
- Accuracy: **92.0%**
- Cohen's kappa: **0.85** (agreement beyond chance)

### Per-class precision / recall

```
              precision    recall  f1-score   support

    positive       0.97      0.97      0.97        31
     neutral       0.80      0.57      0.67         7
    negative       0.86      1.00      0.92        12

    accuracy                           0.92        50
   macro avg       0.87      0.85      0.85        50
weighted avg       0.92      0.92      0.91        50
```

### Confusion matrix (rows = human, columns = LLM)

|                |   llm:positive |   llm:neutral |   llm:negative |
|:---------------|---------------:|--------------:|---------------:|
| human:positive |             30 |             1 |              0 |
| human:neutral  |              1 |             4 |              2 |
| human:negative |              0 |             0 |             12 |

### Disagreements (4)

- **Royal Match [tr]** human=`neutral` llm=`negative`: "güzel oyun ama sürekli para istemek için geçirtmiyor bölümleri" (LLM summary: User notes the game is nice but prevents level completion to constantly demand money.)
- **Brawl Stars [tr]** human=`positive` llm=`neutral`: "çok güzel oyun ama hiç istediğim karakterler çıkmıyor he birde bi itirafım var ben kaybedince veya bizim takıma kötü oynuyorsunuz işareti yapanları şikayet ediyom🤭" (LLM summary: The user complains about never getting desired characters from drops.)
- **Royal Match [tr]** human=`neutral` llm=`positive`: "oyuna altın ve özel güçleri paylaşıma gelsin" (LLM summary: Requests the ability to share gold and power-ups in the game.)
- **Brawl Stars [en]** human=`neutral` llm=`negative`: "Fun game, pay to play isn't overly favored. new ban first ranked mode doesn't work correctly. I don't care to ban someone I just want to pick on and it never works correctly" (LLM summary: The user reports that the new ban-first ranked mode does not work correctly.)

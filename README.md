# OpsRoute AI

Aplicatie Streamlit pentru proiectul la **Inteligenta Artificiala**, construita pe tema: optimizarea rutelor pentru interventii IT si clasificarea textelor in limba engleza.

## Ce contine

- **TSP:** Backtracking (BKT), Nearest Neighbour (NN), Hill Climbing (HC), Simulated Annealing (SA), Algoritm Genetic (GA);
- parametri configurabili pentru SA si GA;
- grafice de ruta, cost, timp, cost versus timp, convergenta si scalabilitate;
- benchmark comparativ simplu si benchmark complex;
- export CSV pentru matricea de adiacenta si rezultate;
- **NLP:** dataset-ul 20 Newsgroups - IT din laborator, TF-IDF configurabil, studiu unigrame/bigrame/trigrame, Naive Bayes, Linear SVM, Logistic Regression, Random Forest;
- pagina cu echipa `print("ez")`.

## Pornire

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Prima rulare a dataset-ului 20 Newsgroups necesita conexiune la internet, deoarece scikit-learn il descarca si il pastreaza local in cache.

## Demonstratie recomandata

1. TSP / rulare individuala: NN, HC, SA, GA pe N=12;
2. BKT numai pe N=8-10;
3. Dashboard comparativ: N=20, 3 rulari pentru algoritmii stocastici;
4. Benchmark complex: N=10, 20, 50 si, daca PC-ul permite, 75 sau 100;
5. NLP: 20 Newsgroups - IT + Linear SVM + n-gram 2;
6. pagina Informatii echipa.

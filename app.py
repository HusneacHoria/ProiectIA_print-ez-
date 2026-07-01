"""OpsRoute AI - aplicatie Streamlit pentru TSP si NLP."""
from __future__ import annotations

import base64
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from algorithms.backtracking import solve_backtracking
from algorithms.genetic_algorithm import solve_ga
from algorithms.hill_climbing import solve_hill_climbing
from algorithms.nearest_neighbor import solve_nn
from algorithms.simulated_annealing import solve_sa
from algorithms.tsp_utils import (
    distance_matrix,
    generate_locations,
    location_name,
    plot_history,
    plot_route,
)
from nlp.data_loader import load_dataset_by_name
from nlp.models import compare_dictionary_settings, compare_models, train_evaluate


st.set_page_config(page_title='OpsRoute AI', page_icon='🧠', layout='wide')


st.markdown(
    """
    <style>
      .block-container {padding-top: 1.3rem; padding-bottom: 1.5rem;}
      div[data-testid="stMetricValue"] {font-size: 1.55rem;}
      div[data-testid="stSidebar"] .stButton > button {width: 100%;}
      .project-card {
          border: 1px solid #dbe4f0; border-radius: 14px; padding: 18px;
          background: linear-gradient(135deg, #f8fbff, #eff6ff);
          min-height: 165px;
      }
      .team-card {
          border: 1px solid #dbe4f0; border-radius: 16px; padding: 20px;
          background: #ffffff; text-align: center;
      }
      .team-card h3 {color: #111827 !important; font-size: 2rem; font-weight: 700;}
      .team-card p {color: #334155 !important;}
      .small-note {color: #516174; font-size: .93rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_map(n: int, seed: int):
    locations = generate_locations(n, seed)
    return locations, distance_matrix(locations)


@st.cache_data(show_spinner=False)
def cached_nlp(name: str, limit: int):
    return load_dataset_by_name(name, limit)


def image_as_data_uri(path: str) -> str | None:
    image_path = Path(path)
    if not image_path.exists():
        return None
    raw = base64.b64encode(image_path.read_bytes()).decode('utf-8')
    suffix = image_path.suffix.lower().replace('.', '')
    if suffix == 'jpg':
        suffix = 'jpeg'
    return f'data:image/{suffix};base64,{raw}'


def result_title(result: dict) -> str:
    cost = result.get('cost')
    cost_text = 'fara solutie' if cost is None else f'{cost:.2f}'
    return f"{result['algorithm']} | cost = {cost_text}"


def show_result(locations, result: dict) -> None:
    """Afiseaza compact rezultatul unui algoritm TSP."""
    c1, c2, c3 = st.columns(3)
    c1.metric('Algoritm', result['algorithm'])
    c2.metric('Cost ruta', '—' if result.get('cost') is None else f"{result['cost']:.2f}")
    c3.metric('Timp executie', f"{result['execution_time']:.5f} s")

    route = result.get('route')
    if route and len(route) > 1:
        route_names = [location_name(index) for index in route]
        route_names.append(location_name(route[0]))
        st.markdown('#### Ruta obtinuta')
        st.code('  →  '.join(route_names), language=None)
        st.pyplot(plot_route(locations, route, result_title(result)), clear_figure=True)
    elif result.get('cost') is None:
        st.warning('Nu s-a gasit o solutie completa in limitele alese. Mareste timpul sau limita de stari.')

    if result.get('history'):
        st.pyplot(plot_history(result['history'], f"Convergenta - {result['algorithm']}"), clear_figure=True)

    extra = []
    if 'explored_states' in result:
        extra.append(f"**Stari explorate:** {result['explored_states']}")
    if 'stopped_reason' in result:
        extra.append(f"**Oprire:** {result['stopped_reason']}")
    if 'restarts' in result:
        extra.append(f"**Restarturi:** {result['restarts']}")
    if extra:
        st.info(' | '.join(extra))


def run_solver(name: str, dist, seed: int, fast: bool = False) -> dict:
    """Configuratii standard folosite de benchmark-uri."""
    if name == 'BKT':
        return solve_backtracking(dist, 0, 6 if not fast else 3, 650_000, True)
    if name == 'NN':
        return solve_nn(dist, 0)
    if name == 'HC':
        return solve_hill_climbing(dist, 12 if not fast else 7, 350 if not fast else 180, 'Nearest Neighbour', seed)
    if name == 'SA':
        return solve_sa(dist, 1200.0, 0.995, 6000 if not fast else 2500, 'Nearest Neighbour', seed)
    if name == 'GA':
        return solve_ga(dist, 100 if not fast else 60, 300 if not fast else 140, 0.12, 0.85, 4, 3, seed)
    raise ValueError('Algoritm necunoscut')


def render_team() -> None:
    st.title('print("ez") - Informatii echipa')
    st.caption('Proiect la disciplina Inteligenta Artificiala | An universitar 2025-2026')
    st.markdown('---')

    left, right = st.columns([1, 1.35])
    with left:
        photo_uri = image_as_data_uri('assets/horia.jpg')
        if photo_uri:
            st.markdown(
                f"""
                <div class="team-card">
                    <img src="{photo_uri}" style="height:370px;width:100%;object-fit:cover;border-radius:12px;" />
                    <h3 style="margin:14px 0 4px 0; color:#111827;">Husneac Horia-Andrei</h3>
                    <p class="small-note" style="margin:0; color:#334155;">Rol: implementare completa - algoritmi, NLP, interfata, testare</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning('Lipseste assets/horia.jpg')
    with right:
        st.subheader('Despre proiect')
        st.write(
            'OpsRoute AI este o aplicatie pentru planificarea rutelor de interventie in infrastructura IT '
            'si pentru clasificarea automata a mesajelor in limba engleza.'
        )
        st.markdown(
            """
            **Tema:** optimizarea interventiilor IT prin TSP si clasificarea mesajelor prin NLP  
            **Disciplina:** Inteligenta Artificiala  
            **An universitar:** 2025-2026  
            **Echipa:** `print("ez")`
            """
        )
        st.subheader('Ce include aplicatia')
        st.write('BKT, NN, HC, SA si GA pentru TSP; grafice de cost, timp, convergenta si benchmark; NLP bazat pe 20 Newsgroups IT, dictionare TF-IDF configurabile si clasificare live.')

    st.markdown('---')
    if st.button('⬅ Inapoi la aplicatie'):
        st.session_state['pagina'] = 'Aplicatie'
        st.rerun()


if 'pagina' not in st.session_state:
    st.session_state['pagina'] = 'Aplicatie'

st.sidebar.markdown('## 🧠 OpsRoute AI')
st.sidebar.caption('Rutare interventii IT + clasificare NLP')
modul = st.sidebar.radio(
    'Selecteaza modulul:',
    ['🗺 Optimizare TSP', '🔤 Clasificare NLP'],
    key='modul_principal',
)
st.sidebar.markdown('---')
if st.sidebar.button('ℹ Informatii echipa'):
    st.session_state['pagina'] = 'Echipa'
    st.rerun()
st.sidebar.caption('Echipa: print("ez")')

if st.session_state['pagina'] == 'Echipa':
    render_team()

elif modul == '🗺 Optimizare TSP':
    st.title('🗺 Optimizare TSP - interventii IT')
    st.write('Implementare, parametrizare si comparare pentru BKT, NN, HC, SA si GA aplicati pe problema comis-voiajorului.')

    tab_run, tab_dashboard, tab_complex = st.tabs([
        '🎛 Rulare individuala',
        '📊 Dashboard comparativ',
        '📈 Benchmark complex',
    ])

    with tab_run:
        st.subheader('Configurare instanta si algoritm')
        col_st, col_dr = st.columns([1, 2])
        with col_st:
            n = st.number_input('Numar de puncte IT (N):', min_value=4, max_value=150, value=12, step=1)
            seed = st.number_input('Seed pentru harta:', min_value=1, max_value=999999, value=42, step=1)
            algorithm = st.selectbox(
                'Alege algoritmul:',
                ['Backtracking (BKT)', 'Nearest Neighbour (NN)', 'Hill Climbing (HC)', 'Simulated Annealing (SA)', 'Algoritm Genetic (GA)'],
            )
            st.markdown('---')
            st.markdown('#### Parametri specifici')
            params = {}
            if algorithm == 'Backtracking (BKT)':
                st.warning('BKT este recomandat numai pentru N <= 10.')
                params['time_limit'] = st.slider('Limita timp (secunde):', 1, 15, 5)
                params['state_limit'] = st.slider('Limita stari explorate:', 50_000, 1_000_000, 500_000, step=50_000)
                params['pruning'] = st.checkbox('Activeaza pruning (lower-bound)', value=True)
            elif algorithm == 'Nearest Neighbour (NN)':
                params['start'] = st.number_input('Nod de pornire:', min_value=0, max_value=int(n)-1, value=0)
                st.info('Algoritm greedy: alege mereu cel mai apropiat punct nevizitat.')
            elif algorithm == 'Hill Climbing (HC)':
                params['restarts'] = st.slider('Numar restarturi:', 1, 50, 12)
                params['iterations'] = st.slider('Iteratii locale maxime:', 50, 1500, 350, step=50)
                params['initial'] = st.selectbox('Solutie initiala:', ['Nearest Neighbour', 'Random'])
            elif algorithm == 'Simulated Annealing (SA)':
                params['temperature'] = st.slider('Temperatura initiala:', 100.0, 10_000.0, 1200.0, step=100.0)
                params['cooling'] = st.slider('Rata racire:', 0.9000, 0.9999, 0.9950, step=0.0005, format='%.4f')
                params['iterations'] = st.slider('Numar iteratii:', 500, 25_000, 6000, step=500)
                params['initial'] = st.selectbox('Solutie initiala:', ['Nearest Neighbour', 'Random'])
            else:
                params['population'] = st.slider('Dimensiune populatie:', 20, 300, 100, step=10)
                params['generations'] = st.slider('Numar generatii:', 20, 1200, 300, step=20)
                params['mutation'] = st.slider('Rata mutatie:', 0.01, 0.50, 0.12, step=0.01)
                params['crossover'] = st.slider('Probabilitate crossover:', 0.40, 1.00, 0.85, step=0.05)
                params['elitism'] = st.slider('Elitism:', 1, 15, 4)
                params['tournament'] = st.slider('Dimensiune turneu:', 2, 8, 3)
            st.markdown('---')
            run = st.button('🚀 Executa algoritmul', type='primary')

        locations, dist = cached_map(int(n), int(seed))
        with col_dr:
            st.pyplot(plot_route(locations, [], 'Harta punctelor de interventie IT'), clear_figure=True)
            matrix_df = pd.DataFrame(dist.round(2), index=[f'P{i}' for i in range(int(n))], columns=[f'P{i}' for i in range(int(n))])
            with st.expander('Vezi matricea de adiacenta / distante'):
                st.dataframe(matrix_df, use_container_width=True)
            st.download_button(
                '💾 Salveaza matricea de adiacenta CSV',
                matrix_df.to_csv().encode('utf-8'),
                file_name=f'matrice_adiacenta_N{n}_seed{seed}.csv',
                mime='text/csv',
            )

        if run:
            try:
                with st.spinner(f'Se executa {algorithm}...'):
                    if algorithm == 'Backtracking (BKT)':
                        result = solve_backtracking(dist, 0, float(params['time_limit']), int(params['state_limit']), bool(params['pruning']))
                    elif algorithm == 'Nearest Neighbour (NN)':
                        result = solve_nn(dist, int(params['start']))
                    elif algorithm == 'Hill Climbing (HC)':
                        result = solve_hill_climbing(dist, int(params['restarts']), int(params['iterations']), params['initial'], int(seed))
                    elif algorithm == 'Simulated Annealing (SA)':
                        result = solve_sa(dist, params['temperature'], params['cooling'], int(params['iterations']), params['initial'], int(seed))
                    else:
                        result = solve_ga(dist, int(params['population']), int(params['generations']), params['mutation'], params['crossover'], int(params['elitism']), int(params['tournament']), int(seed))
                show_result(locations, result)
            except Exception as exc:
                st.error(f'Eroare: {exc}')

    with tab_dashboard:
        st.subheader('Comparatie de performanta pe aceeasi harta')
        c1, c2, c3 = st.columns(3)
        with c1:
            bench_n = st.slider('Numar puncte pentru comparatie:', 5, 60, 20, key='bench_n')
        with c2:
            bench_seed = st.number_input('Seed benchmark:', 1, 999999, 42, key='bench_seed')
        with c3:
            repeats = st.slider('Rulari pentru algoritmii stocastici:', 1, 6, 3, key='repeats')
        if st.button('📊 Ruleaza dashboard comparativ', type='primary'):
            locations, dist = cached_map(int(bench_n), int(bench_seed))
            names = (['BKT'] if bench_n <= 10 else []) + ['NN', 'HC', 'SA', 'GA']
            total = sum(1 if name in ('BKT', 'NN') else repeats for name in names)
            progress = st.progress(0)
            rows, done = [], 0
            for name in names:
                count = 1 if name in ('BKT', 'NN') else repeats
                costs, times = [], []
                for run_index in range(count):
                    result = run_solver(name, dist, int(bench_seed) + run_index, fast=False)
                    if result.get('cost') is not None:
                        costs.append(float(result['cost']))
                        times.append(float(result['execution_time']))
                    done += 1
                    progress.progress(min(done / total, 1.0))
                if costs:
                    rows.append({
                        'Algoritm': name,
                        'Cost minim': min(costs),
                        'Cost mediu': sum(costs) / len(costs),
                        'Timp mediu (s)': sum(times) / len(times),
                        'Rulari': count,
                    })
            df = pd.DataFrame(rows)
            st.dataframe(df.style.format({'Cost minim': '{:.2f}', 'Cost mediu': '{:.2f}', 'Timp mediu (s)': '{:.5f}'}), use_container_width=True)
            a, b = st.columns(2)
            with a:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(df['Algoritm'], df['Cost mediu'])
                ax.set_title('Cost mediu al rutei')
                ax.set_ylabel('Cost')
                ax.tick_params(axis='x', rotation=28)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            with b:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(df['Algoritm'], df['Timp mediu (s)'])
                ax.set_title('Timp mediu de executie')
                ax.set_ylabel('Secunde')
                ax.tick_params(axis='x', rotation=28)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            fig, ax = plt.subplots(figsize=(8, 4.6))
            ax.scatter(df['Timp mediu (s)'], df['Cost mediu'], s=100)
            for _, row in df.iterrows():
                ax.annotate(row['Algoritm'], (row['Timp mediu (s)'], row['Cost mediu']), xytext=(6, 6), textcoords='offset points')
            ax.set_title('Performanta: cost versus timp')
            ax.set_xlabel('Timp mediu (s)')
            ax.set_ylabel('Cost mediu')
            ax.grid(alpha=.3)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            st.download_button('💾 Descarca benchmark CSV', df.to_csv(index=False).encode('utf-8'), 'benchmark_tsp.csv', 'text/csv')
            st.caption('Pentru N > 10, BKT este omis deoarece timpul sau creste exponential.')

    with tab_complex:
        st.subheader('Benchmark complex - scalabilitate')
        st.write('Ruleaza NN, HC, SA si GA pe mai multe dimensiuni ale problemei si produce grafice N versus cost / timp.')
        complex_sizes = st.multiselect('Dimensiuni N:', [10, 20, 35, 50, 75, 100], default=[10, 20, 50])
        complex_seed = st.number_input('Seed benchmark complex:', 1, 999999, 2026, key='complex_seed')
        if st.button('📈 Ruleaza benchmark complex', type='primary'):
            if not complex_sizes:
                st.warning('Alege cel putin o dimensiune N.')
            else:
                rows = []
                algorithms = ['NN', 'HC', 'SA', 'GA']
                progress = st.progress(0)
                total = len(complex_sizes) * len(algorithms)
                done = 0
                for size in complex_sizes:
                    _, dist = cached_map(int(size), int(complex_seed) + int(size))
                    for name in algorithms:
                        result = run_solver(name, dist, int(complex_seed) + int(size), fast=True)
                        rows.append({'N': size, 'Algoritm': name, 'Cost': result['cost'], 'Timp (s)': result['execution_time']})
                        done += 1
                        progress.progress(done / total)
                df = pd.DataFrame(rows)
                st.dataframe(df.style.format({'Cost': '{:.2f}', 'Timp (s)': '{:.5f}'}), use_container_width=True)
                for column, title, ylabel in [('Cost', 'Scalabilitate - cost ruta', 'Cost'), ('Timp (s)', 'Scalabilitate - timp executie', 'Secunde')]:
                    fig, ax = plt.subplots(figsize=(9, 4.5))
                    for name in algorithms:
                        part = df[df['Algoritm'] == name].sort_values('N')
                        ax.plot(part['N'], part[column], marker='o', label=name)
                    ax.set_title(title)
                    ax.set_xlabel('Numar puncte (N)')
                    ax.set_ylabel(ylabel)
                    ax.legend()
                    ax.grid(alpha=.3)
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                st.download_button('💾 Descarca benchmark complex CSV', df.to_csv(index=False).encode('utf-8'), 'benchmark_complex_tsp.csv', 'text/csv')

else:
    st.title('🔤 Clasificare NLP')
    st.write('Clasificare configurabila a textelor in limba engleza prin TF-IDF, n-grame si patru clasificatori.')
    st.caption('Dataset din laborator: 20 Newsgroups - categorii IT. Dictionarele TF-IDF pot folosi unigrame, bigrame sau trigrame.')
    tab_train, tab_compare, tab_dictionary, tab_live = st.tabs([
        '🎛 Antrenare si evaluare',
        '📊 Comparare modele',
        '📚 Studiu dictionare TF-IDF',
        '✍ Predictie live',
    ])

    with tab_train:
        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.info('Dataset selectat: 20 Newsgroups - IT')
            limit = st.slider('Exemple pentru antrenare:', 1000, 5000, 3500, step=500)
            model = st.selectbox('Model:', ['Naive Bayes', 'Linear SVM', 'Logistic Regression', 'Random Forest'])
            ngram = st.selectbox('N-gram maxim:', [1, 2, 3], index=1)
            features = st.select_slider('Numar maxim caracteristici TF-IDF:', options=[1000, 2000, 5000, 10000, 20000], value=5000)
            train = st.button('🚀 Incarca datele si antreneaza modelul', type='primary')
        with c2:
            st.markdown(
                """
                **Parametrizare NLP din laborator:**  
                - `n-gram = 1`: dictionar cu cuvinte individuale;  
                - `n-gram = 2/3`: dictionar cu expresii de doua sau trei cuvinte;  
                - `max_features`: dimensiunea maxima a dictionarului TF-IDF;  
                - se compara Naive Bayes, SVM, Logistic Regression si Random Forest.
                """
            )
        if train:
            try:
                with st.spinner('Se incarca 20 Newsgroups IT si se antreneaza modelul...'):
                    xtr, xte, ytr, yte, labels, pretty = cached_nlp('20 Newsgroups - IT', int(limit))
                    result = train_evaluate(xtr, xte, ytr, yte, model, int(ngram), int(features))
                st.session_state['nlp_pipe'] = result['pipeline']
                st.session_state['nlp_labels'] = labels
                st.session_state['nlp_dataset'] = pretty
                metrics = st.columns(5)
                metrics[0].metric('Accuracy', f"{result['accuracy']:.3f}")
                metrics[1].metric('Precision', f"{result['precision']:.3f}")
                metrics[2].metric('Recall', f"{result['recall']:.3f}")
                metrics[3].metric('F1-score', f"{result['f1']:.3f}")
                metrics[4].metric('Timp antrenare', f"{result['train_time']:.2f} s")
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.heatmap(result['confusion'], annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
                ax.set_xlabel('Predictie')
                ax.set_ylabel('Clasa reala')
                ax.set_title(f'Matrice de confuzie - {model}')
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            except Exception as exc:
                st.error(f'Eroare la dataset/model: {exc}')

    with tab_compare:
        st.info('Compararea foloseste dataset-ul 20 Newsgroups - IT din laborator.')
        compare_limit = st.slider('Exemple:', 1000, 5000, 3500, step=500, key='compare_limit')
        compare_ngram = st.selectbox('N-gram maxim:', [1, 2, 3], index=1, key='compare_ngram')
        compare_features = st.select_slider('Max features:', options=[1000, 2000, 5000, 10000, 20000], value=5000, key='compare_features')
        if st.button('📊 Compara toate cele patru modele', type='primary'):
            try:
                with st.spinner('Compararea poate dura, mai ales pentru Random Forest...'):
                    xtr, xte, ytr, yte, labels, pretty = cached_nlp('20 Newsgroups - IT', int(compare_limit))
                    rows, _ = compare_models(xtr, xte, ytr, yte, int(compare_ngram), int(compare_features))
                df = pd.DataFrame(rows)
                st.dataframe(df.style.format({'Accuracy': '{:.3f}', 'Precision': '{:.3f}', 'Recall': '{:.3f}', 'F1': '{:.3f}', 'Training time (s)': '{:.2f}'}), use_container_width=True)
                fig, ax = plt.subplots(figsize=(8, 4.5))
                x = range(len(df))
                ax.bar([i - .2 for i in x], df['Accuracy'], width=.2, label='Accuracy')
                ax.bar(x, df['F1'], width=.2, label='F1')
                ax.bar([i + .2 for i in x], df['Training time (s)'] / max(1, df['Training time (s)'].max()), width=.2, label='Timp normalizat')
                ax.set_xticks(list(x), df['Model'], rotation=22)
                ax.set_ylim(0, 1.1)
                ax.set_title('Comparare modele NLP')
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
                st.download_button('💾 Descarca metrici NLP CSV', df.to_csv(index=False).encode('utf-8'), 'benchmark_nlp.csv', 'text/csv')
            except Exception as exc:
                st.error(f'Eroare la comparare: {exc}')

    with tab_dictionary:
        st.subheader('Studiu al dictionarelor TF-IDF')
        st.write('Aceasta sectiune compara dictionare bazate pe unigrame, bigrame si trigrame, pe acelasi dataset IT. Este o extensie directa a cerintelor de laborator pentru ngram_range si max_features.')
        d1, d2, d3 = st.columns(3)
        with d1:
            dictionary_model = st.selectbox('Model pentru studiu:', ['Naive Bayes', 'Linear SVM', 'Logistic Regression', 'Random Forest'], index=1, key='dictionary_model')
        with d2:
            dictionary_limit = st.select_slider('Exemple pentru studiu:', options=[1000, 2000, 3500, 5000], value=3500, key='dictionary_limit')
        with d3:
            dictionary_features = st.select_slider('Max features dictionar:', options=[1000, 2000, 5000, 10000], value=5000, key='dictionary_features')
        if st.button('📚 Compara unigrame, bigrame si trigrame', type='primary'):
            try:
                with st.spinner('Se construieste fiecare dictionar TF-IDF...'):
                    xtr, xte, ytr, yte, labels, pretty = cached_nlp('20 Newsgroups - IT', int(dictionary_limit))
                    dictionary_rows = compare_dictionary_settings(xtr, xte, ytr, yte, dictionary_model, int(dictionary_features))
                df_dict = pd.DataFrame(dictionary_rows)
                st.dataframe(df_dict.style.format({'Accuracy': '{:.3f}', 'Precision': '{:.3f}', 'Recall': '{:.3f}', 'F1': '{:.3f}', 'Training time (s)': '{:.2f}'}), use_container_width=True)
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.bar(df_dict['Dictionar TF-IDF'], df_dict['F1'])
                ax.set_ylim(0, 1.05)
                ax.set_ylabel('F1-score')
                ax.set_title(f'Impactul dictionarului TF-IDF - {dictionary_model}')
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
                st.download_button('💾 Descarca studiul dictionarelor CSV', df_dict.to_csv(index=False).encode('utf-8'), 'studiu_dictionare_tfidf.csv', 'text/csv')
            except Exception as exc:
                st.error(f'Eroare la studiul dictionarelor: {exc}')

    with tab_live:
        st.subheader('Predictie live')
        text = st.text_area('Introdu un mesaj in engleza:', 'The graphics driver fails after the Windows update.', height=130)
        if st.button('🔎 Prezice categoria', type='primary'):
            if 'nlp_pipe' not in st.session_state:
                st.warning('Antreneaza mai intai un model in primul tab.')
            else:
                started = time.perf_counter()
                label = int(st.session_state['nlp_pipe'].predict([text])[0])
                elapsed = time.perf_counter() - started
                labels = st.session_state['nlp_labels']
                category = labels[label] if 0 <= label < len(labels) else str(label)
                st.success(f'Categoria prezisa: **{category}**')
                st.caption(f"Dataset: {st.session_state.get('nlp_dataset', '')} | timp predictie: {elapsed:.5f} s")

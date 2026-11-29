# Segmentazione dei clienti di un e-commerce: RFM e K-Means

![Python](https://img.shields.io/badge/Python-pandas%20%7C%20scikit--learn-blue) ![Tecniche](https://img.shields.io/badge/RFM-K--Means-orange) ![Dati](https://img.shields.io/badge/dati-reali%20(UCI)-green)

Segmentazione di **5.833 clienti** di un e-commerce britannico (Online Retail II, ~1 milione di transazioni reali
2009-2011) per decidere **a chi** rivolgere **quale** azione di marketing.
Il risultato finale è una **lista clienti pronta per il CRM**, con segmento e azione consigliata.

➡️ **[Apri il notebook con tutti i risultati](notebooks/segmentazione_clienti.ipynb)**

---

## Cosa ho fatto

1. **Pulizia di dati transazionali reali** ([`src/rfm.py`](src/rfm.py)): duplicati, vendite senza cliente,
   codici non-prodotto (spese postali, commissioni) e **abbinamento degli storni agli acquisti annullati**.
   Da 1.067.371 a 769.725 righe, ogni passaggio documentato.
2. **Calcolo RFM** (Recency, Frequency, Monetary) per ogni cliente.
3. **Segmentazione a regole**: punteggi 1-5 per quintili e mappa classica in 10 segmenti (Champions, Fedeli, A rischio...).
4. **Segmentazione statistica con K-Means** su dati log-trasformati e standardizzati; scelta di k con
   metodo del gomito e coefficiente di silhouette; confronto con i segmenti RFM.
5. **Validazione sul futuro**: segmenti calcolati con i dati fino a giugno 2011 e confrontati con il
   comportamento reale dei 6 mesi successivi.
6. **Piano d'azione** per segmento ed export in [`output/segmenti_clienti.csv`](output/segmenti_clienti.csv).

## Risultati principali

**Il fatturato è molto concentrato:** il 20% dei clienti genera il 77% del fatturato.
I **Champions** sono il 15% dei clienti ma valgono il **53% del fatturato**.

![Segmenti](images/03_segmenti_clienti_fatturato.png)

**I segmenti prevedono il comportamento futuro.** Su 6 mesi che la segmentazione non aveva visto,
il 90% dei Champions ha comprato di nuovo (spesa media £3.628), contro il 22% dei Dormienti (£120).
I clienti "A rischio" e "Da non perdere" tornano ancora in 4 casi su 10: vale la pena riattivarli subito.

![Validazione](images/06_validazione_segmenti.png)

**Il K-Means conferma la struttura** con 4 cluster (Top clienti, Recenti da sviluppare, In raffreddamento, Persi),
in buona parte coerenti con i segmenti RFM. Per l'uso quotidiano scelgo l'RFM, più fine e più facile da spiegare.

![Profilo cluster](images/05_profilo_cluster.png)

## Azioni consigliate

| Segmento | % clienti | % fatturato | Azione |
|---|---|---|---|
| Champions | 15% | 53% | Programma VIP, accesso anticipato alle novità, richiesta di recensioni e referral |
| Fedeli | 19% | 27% | Upselling e cross-selling, sconti a volume |
| Potenziali fedeli | 12% | 4% | Programma fedeltà, raccomandazioni personalizzate |
| A rischio | 13% | 6% | Campagna di riattivazione personalizzata |
| Da non perdere | 1% | 3% | Contatto diretto dell'account manager |
| Dormienti | 26% | 4% | Campagne a basso costo, poi ridurre i contatti |

(tabella completa con tutti i 10 segmenti nel notebook)

## Struttura del progetto

```
├── notebooks/segmentazione_clienti.ipynb  # analisi completa
├── src/rfm.py                             # pulizia, calcolo RFM, segmenti, validazione
├── src/plot_style.py                      # stile comune dei grafici
├── scripts/download_data.py               # scarica il dataset pubblico
├── output/segmenti_clienti.csv            # lista clienti con segmento (per il CRM)
└── images/                                # grafici usati in questo README
```

## Come riprodurre

```bash
git clone https://github.com/Tiziano0611/customer-segmentation-rfm.git
cd customer-segmentation-rfm
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook notebooks/segmentazione_clienti.ipynb
```

## Dati

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository
(Chen, 2019, licenza CC BY 4.0): transazioni dal 01/12/2009 al 09/12/2011 di un e-commerce britannico
di articoli da regalo, con molti clienti grossisti. Importi in sterline.

**Limiti e prossimi passi:** clienti B2B e B2C sono mescolati (andrebbero segmentati separatamente);
un modello probabilistico (BG/NBD + Gamma-Gamma) permetterebbe di stimare il valore futuro (CLV) di ogni cliente.

---

<details>
<summary>🇬🇧 English summary</summary>

Customer segmentation for a UK online retailer (UCI Online Retail II, ~1M real transactions).
Thorough data cleaning (including matching cancellations to their original purchases), RFM scoring with a
10-segment map, K-Means clustering (log transform, scaling, elbow + silhouette) and an out-of-time validation:
segments built on data up to June 2011 predict the next 6 months (90% of Champions buy again vs 22% of
Hibernating customers). Output: a CRM-ready customer list with segment and recommended action.
</details>

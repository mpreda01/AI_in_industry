# Presentazione Parte 1: struttura (bozza)

Numeri: medie su 3 seed, da [results/ablation/evaluations.csv](../results/ablation/evaluations.csv).
**full** = immagine intera 1440×704; **tiled** = finestre 256×256 sovrapposte.
`[FIG]` figura da preparare, `[TODO]` dato mancante, `[DECIDERE]` scelta aperta.

---

## 0. Titolo e obiettivo (1 slide)
- Da una sola immagine RGB, un'unica rete produce **segmentazione semantica** (19 classi) e **profondità metrica**.
- Tre architetture multi-task: **joint**, **branched**, **adaptive bins**.
- `[FIG]` RGB | GT semseg | GT depth.

## 1. Task, dataset e metriche (1 slide)
- **Synscapes**: scene stradali sintetiche; split 20000 / 2500 / 2500; profondità 4–300 m.
- Training su crop 256×256, test sull'immagine intera. Serve a spiegare il capitolo 5.
- Metriche: **mIoU** ↑ e **SI-logRMSE** ↓.
- Setup comune: ResNet-18 senza pretraining, Adam 1e-4, 50 epoch, batch 64, 3 seed.

---

## 2. Baseline DeepLabV3+ (2 slide)

**2.1 Cosa abbiamo implementato**
- **ASPP**: conv dilatate a più rate più global pooling, per il contesto multi-scala.
- **Decoder con skip connection** dalle feature a 1/4, per i bordi e i dettagli fini.
- Testa di profondità `exp(x)`, che garantisce profondità positive.
- `[FIG]` Schema encoder → ASPP → decoder.

**2.2 Risultati**

| Modello (test) | mIoU | SI-log |
| --- | ---: | ---: |
| Baseline segmentazione | 83.4 | – |
| Baseline profondità | – | 19.8 |

- Sono i riferimenti single-task con cui si confrontano tutti i modelli multi-task.

---

## 3. Loss di profondità e bilanciamento dei task (2 slide)

**3.1 Normalizzazione della loss: la scelta che ha cambiato tutto**
- Problema: la L1 in metri (circa 4.4) schiaccia la cross-entropy (circa 0.3), e la profondità domina il gradiente.
- Soluzione nostra: dividere il residuo per la deviazione standard della profondità (29 m).
- Effetto sul joint: la mIoU passa da **65.8 a 82.8**, a parità di profondità. Il calo era concentrato sulle classi
  piccole (bicycle −35, pole −21). La run senza normalizzazione ha un solo seed.

**3.2 Loss SILog (implementata da noi)**
- `sqrt(Var(ε) + λ·E[ε]²)` con `ε = log gt − log pred` e λ = 0.15: invariante alla scala più un vincolo che
  mantiene la profondità metrica.

| Baseline profondità (val) | SI-log full | SI-log tiled |
| --- | ---: | ---: |
| L1 normalizzata | 19.9 | 19.3 |
| SILog | 22.2 | **17.2** (il migliore in assoluto) |

---

## 4. Multi-task: joint e branched (3 slide)

**4.1 Architetture**
- **Joint**: tutto condiviso, l'ultima conv dà 19 + 1 canali.
- **Branched** (implementato da noi): encoder condiviso, ASPP e decoder separati per ogni task.
- `[FIG]` I due schemi affiancati.

**4.2 Risultati (test)**

| Modello | mIoU | SI-log full | SI-log tiled | Parametri |
| --- | ---: | ---: | ---: | ---: |
| Baseline (2 modelli) | 83.4 | 19.8 | 19.3 | `[TODO]` |
| Joint | 82.8 | 21.1 | 18.5 | 16.6 M |
| Branched | **83.8** | **19.2** | **18.3** | 22.0 M |

- Il branched è pari o migliore dei single-task su entrambi i task, con il 33% di parametri in più.
- Il joint perde un po': le stesse feature devono servire classificazione e regressione.
- `[TODO]` Memoria GPU e tempo per epoch.
- `[DECIDERE]` Usare SI-log full o tiled come numero principale.

**4.3 Ablation: ASPP e skip connection (val)**

| Variante | mIoU | SI-log full | SI-log tiled |
| --- | ---: | ---: | ---: |
| Branched completo | `[TODO]` | 19.3 | 18.3 |
| Branched senza skip | 80.3 | 20.3 | 19.2 |
| Branched senza ASPP | 84.6 | 18.1 | 19.1 |
| Joint completo | `[TODO]` | 21.1 | 18.5 |
| Joint senza ASPP | 84.0 | 18.2 | 19.2 |

- La skip connection vale circa +3.4 mIoU.
- Senza ASPP i risultati migliorano a immagine intera e peggiorano valutando a tile: il global pooling dell'ASPP
  soffre del cambio di risoluzione tra training e test.

---

## 5. Adaptive bins (AdaBins) (4 slide, il capitolo centrale)

**5.1 Idea e architettura (implementata da zero)**
- La profondità diventa una **classificazione su bin**; il valore finale è `Σ p_k · c_k`, continuo e differenziabile.
- I **bin sono predetti per ogni immagine**: 256 latenti estratti dal bottleneck (griglia 16×16) → Transformer
  (self-attention multi-head scritta da noi) → larghezze dei bin → centri ordinati.
- Probabilità per pixel = softmax della similarità tra feature e latenti. Loss ausiliaria chamfer sui centri.
- `[FIG]` Diagramma a blocchi.

**5.2 Il problema: a immagine intera non funziona**
- In training la loss è buona; sull'immagine intera la **SI-log è circa 43**, contro 19.8 della baseline.

**5.3 La nostra diagnosi e soluzione**
- Causa: i latenti dipendono dalla dimensione dell'input. Una feature map 64×64 in training contro 360×176 in test,
  sempre ridotta a 16×16: il rapporto d'aspetto si deforma e il campionamento cambia.
- Verifica senza riallenare: inferenza **tiled** a 256×256, cioè la stessa geometria del training.

| Test | SI-log full | SI-log tiled |
| --- | ---: | ---: |
| Adaptive bins | 43.5 | **18.6** |
| Baseline profondità | 19.8 | 19.3 |

**5.4 Ablation: cosa conta davvero (val, tiled)**

| Variante | SI-log |
| --- | ---: |
| Standard (2 layer Transformer) | 18.6 |
| 0 / 1 / 3 layer | 18.6 / 18.6 / 18.7 |
| Senza positional embedding | 18.6 |
| Senza chamfer | 18.3 |
| 0 layer, senza chamfer | **18.2** |

- Il Transformer non porta guadagno; togliere la chamfer aiuta. Funziona la testa a bin, non l'adattività.
- `[DECIDERE]` Come presentarlo: risultato negativo, oppure "la testa a bin funziona, l'attenzione no".

---

## 6. Riepilogo finale sul test set (1 slide)

| Modello | mIoU | SI-log full | SI-log tiled |
| --- | ---: | ---: | ---: |
| Baseline segmentazione | 83.4 | – | – |
| Baseline profondità | – | 19.8 | 19.3 |
| Joint | 82.8 | 21.1 | 18.5 |
| Branched | **83.8** | **19.2** | 18.3 |
| Adaptive bins (migliore) | – | 40.5 | **18.2** |

- `[FIG]` Predizioni qualitative a confronto.

## 7. Conclusioni (1 slide)
1. **Bilanciare le loss** conta più dell'architettura: +17 mIoU.
2. Il **branched** è il miglior compromesso multi-task.
3. La **differenza di risoluzione tra training e test** spiega i risultati di adaptive bins, ASPP e SILog; l'inferenza
   tiled la risolve.
4. Limiti e sviluppi: niente pretraining né augmentation; da provare il training a risoluzione piena.

## Appendice (riserva per le domande)
- IoU per classe; curve di training ([results/ablation/curves.csv](../results/ablation/curves.csv)).
- Riproducibilità: una config per esperimento, 3 seed, test set usato solo a configurazioni congelate.

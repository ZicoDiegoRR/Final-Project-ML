# Laporan Skenario 6 — Deteksi Zero-Day (Train Normal-Only Novelty Detection)

- **Data Train**: `145,585` baris (`Normal`: `87,832` untuk *fit* 100%, `Anomali`: `57,753` untuk evaluasi tambahan).
- **Data Test**: `311,029` baris (`Normal`: `60,593`, `Known Attack`: `231,707`, `Zero-Day Attack`: `18,729`).
- **Rate Key Utama**: `0.1` | **Model Terbaik (`PR_AUC`)**: **`IsolationForest`** (`PR_AUC=0.9899`, `F1=0.9509`, `Overall_Recall=0.9124`, `ZeroDay_Recall=0.1861`, `FPR=0.0272`).
- **Efisiensi Model Terbaik**: `Fit_Time_s=22.5200s`, `Fit_PeakRAM_MB=317.78 MB`, `Pred_Time_s=64.8917s`, `Pred_PeakRAM_MB=55.67 MB`.

## Ringkasan Model pada `RATE_KEY = 0.1`
| Model | PR_AUC | F1 | Overall_Recall | ZeroDay_Recall | Known_Recall | Precision | FPR | TNR | Fit_Time_s | Fit_PeakRAM_MB | Pred_Time_s | Pred_PeakRAM_MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IsolationForest | 0.9899 | 0.9509 | 0.9124 | 0.1861 | 0.9712 | 0.9928 | 0.0272 | 0.9728 | 22.5200 | 317.7773 | 64.8917 | 55.6680 |
| KMedoids_Dist | 0.9883 | 0.8012 | 0.6753 | 0.0759 | 0.7237 | 0.9849 | 0.0427 | 0.9573 | 23.8665 | 202.5820 | 0.8771 | 281.8242 |
| OneClassSVM_RBF | 0.9851 | 0.9483 | 0.9393 | 0.4347 | 0.9801 | 0.9574 | 0.1730 | 0.8270 | 2.4426 | 54.1328 | 31.7579 | 282.4102 |
| DBSCAN_CoreDist | 0.9797 | 0.9656 | 0.9508 | 0.3437 | 0.9999 | 0.9808 | 0.0768 | 0.9232 | 8.8553 | 860.9258 | 83.8552 | 151.7812 |
| LOF_novelty | 0.9400 | 0.9625 | 0.9863 | 0.8612 | 0.9964 | 0.9399 | 0.2606 | 0.7394 | 86.1793 | 22.7930 | 465.3186 | 182.8672 |

## Ringkasan Terbaik per `Rate_Key`
| Rate_Key | Model | PR_AUC | F1 | Overall_Recall | ZeroDay_Recall | FPR | Fit_Time_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | IsolationForest | 0.9940 | 0.9477 | 0.9020 | 0.1611 | 0.0064 | 18.5247 |
| 0.05 | LOF_novelty | 0.9400 | 0.9673 | 0.9740 | 0.7258 | 0.1643 | 10.2425 |
| 0.1 | DBSCAN_CoreDist | 0.9797 | 0.9656 | 0.9508 | 0.3437 | 0.0768 | 8.8553 |
| 0.2 | DBSCAN_CoreDist | 0.9768 | 0.9627 | 0.9641 | 0.5196 | 0.1600 | 10.3279 |
| 0.3 | DBSCAN_CoreDist | 0.9851 | 0.9553 | 0.9802 | 0.7351 | 0.2968 | 10.2047 |
| 0.4 | IsolationForest | 0.9892 | 0.9568 | 1.0000 | 0.9999 | 0.3729 | 23.5170 |

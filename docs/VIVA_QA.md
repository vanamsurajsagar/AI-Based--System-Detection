# Viva questions and answers (60)

**Q1. What is cybersecurity?**  
Protecting systems, networks and data from digital attacks, damage or unauthorised access.

**Q2. What is network security?**  
The subset of cybersecurity that protects data in transit and network infrastructure (firewalls, IDS/IPS, segmentation, encryption).

**Q3. What is an IDS?**  
A system that monitors traffic or hosts and raises alerts on suspicious activity. It detects; it does not block.

**Q4. IDS vs IPS?**  
IPS sits inline and can block/drop traffic automatically; IDS is passive and only alerts. Mine is an IDS and never blocks.

**Q5. Signature-based vs anomaly-based detection?**  
Signature: match known attack patterns - precise but blind to new attacks. Anomaly: flag deviations from normal - finds novel attacks but more false positives.

**Q6. Which category is your system?**  
Supervised-ML detection: learns attack patterns from labelled flows, so it generalises beyond exact signatures but only to attacks resembling its training data.

**Q7. What is machine learning?**  
Algorithms that learn patterns from data instead of hand-written rules.

**Q8. Supervised vs unsupervised learning?**  
Supervised uses labelled examples (mine); unsupervised finds structure without labels (e.g. clustering).

**Q9. What is a packet and what is a flow?**  
A packet is one unit of data on the network. A flow aggregates the packets of one conversation (same 5-tuple) into statistics such as duration, packet counts, byte rates.

**Q10. Why flows instead of packets?**  
Flows are compact, hide payload (privacy) and capture behaviour like rates and timing that distinguish attacks.

**Q11. What is a false positive?**  
Normal traffic wrongly flagged as an attack - wastes analyst time and erodes trust.

**Q12. What is a false negative?**  
An attack classified as normal - a missed intrusion; usually the costlier error.

**Q13. Why is accuracy not enough?**  
Classes are imbalanced; a model can have high accuracy while missing most attacks. Use precision, recall, F1, FPR, FNR.

**Q14. Define precision, recall, F1.**  
Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean of both.

**Q15. What is the false-positive rate?**  
FP/(FP+TN): the fraction of normal flows wrongly flagged.

**Q16. What is ROC-AUC?**  
Area under the ROC curve (TPR vs FPR over thresholds); 0.5 = random, 1.0 = perfect ranking. Threshold-independent.

**Q17. What is a confusion matrix?**  
A table of actual vs predicted classes giving TP, TN, FP, FN.

**Q18. Which dataset did you use and why?**  
CIC-IDS2017: public, labelled, realistic benign traffic plus many attack types, flow features ready for ML, widely used so results are comparable.

**Q19. What attacks does it contain?**  
Brute Force (FTP/SSH-Patator), DoS (Hulk, GoldenEye, slowloris, Slowhttptest), Heartbleed, Web attacks, Infiltration, Botnet, PortScan, DDoS.

**Q20. Did you test on real traffic?**  
No. Only the benchmark (and synthetic data for pipeline tests). Real-network performance would need validation.

**Q21. Any criticism of CIC-IDS2017?**  
It is lab-generated (2017) and the literature reports labelling/flow-construction problems, so scores can be optimistic.

**Q22. How did you handle missing and infinite values?**  
Converted inf to NaN, dropped invalid rows during training; at inference rows with <=50% bad cells are median-imputed, others rejected.

**Q23. Why drop IP addresses and timestamps?**  
They identify hosts/times rather than behaviour; keeping them lets the model memorise the lab setup (data leakage).

**Q24. What is data leakage and how did you prevent it?**  
Test information influencing training. I removed identifiers, deduplicated before splitting, split before resampling and fitted scaler/imputer only on training data (inside the Pipeline).

**Q25. How did you handle class imbalance?**  
class_weight='balanced' where supported and a per-class cap on training data; the test set stays untouched.

**Q26. Why a signed log transform?**  
Flow features (bytes/s, durations) are extremely heavy-tailed; log compresses them so scaling and linear/distance models work.

**Q27. Why scale features?**  
Distance/gradient-based models (SVM, KNN, logistic regression) are sensitive to feature magnitude.

**Q28. Why a sklearn Pipeline?**  
Guarantees identical preprocessing in training and inference and prevents leakage.

**Q29. Explain Logistic Regression.**  
A linear model passing a weighted sum through a sigmoid to output a class probability. Fast, interpretable, limited to linear boundaries.

**Q30. Explain a Decision Tree.**  
Splits data by feature thresholds to maximise purity; easy to interpret but overfits when deep.

**Q31. Explain Random Forest.**  
Many decorrelated trees on bootstrap samples with random feature subsets; votes average out overfitting. Provides feature importance.

**Q32. Explain SVM.**  
Finds the maximum-margin boundary; the RBF kernel handles non-linear boundaries. Training scales poorly with rows, so I train it on <=20,000.

**Q33. Explain KNN.**  
Classifies by majority vote of the k nearest training points. No training, but prediction is slow and memory-heavy on large data.

**Q34. Explain Gradient Boosting.**  
Builds trees sequentially, each correcting the previous errors. I use HistGradientBoosting, which is fast on large tabular data.

**Q35. Which model performed best?**  
Read it from the Results chapter generated from my actual run; selection is by F1 among probability-capable models, and I do not claim a winner without those numbers.

**Q36. Why exclude SVM from deployment by default?**  
My SVM has no probability output, so it cannot provide a confidence score; it is still trained and compared.

**Q37. What is binary vs multiclass classification?**  
Binary: Normal vs Attack. Multiclass: which attack family (or Normal).

**Q38. How does the two-stage detection work?**  
The binary model flags attacks; for flagged flows the family model's probabilities (BENIGN zeroed) pick the most likely attack family.

**Q39. What if the family model is unsure or the class is rare?**  
The flow is still flagged by the binary model; rare classes (below the sample threshold) are labelled 'Unclassified Attack'.

**Q40. What is cross-validation?**  
Repeatedly training on k-1 folds and validating on the remaining fold to estimate generalisation more reliably.

**Q41. What is hyper-parameter tuning?**  
Searching model settings (depth, trees...) for the best validation score. I implemented randomised search for Random Forest (--tune).

**Q42. How are alerts generated?**  
Rules: R1 base severity by family; R2 low confidence (<60%) lowers one level; R3 >=100 flows of a family raises one level. Each alert has an explanation and recommended action.

**Q43. Does the system block attacks?**  
No - by design it only recommends actions. Automatic blocking risks outages from false positives.

**Q44. Why SQLite?**  
Serverless, built into Python, zero setup, ideal for a single-user project. Tables: analyses, detections, alerts, model_info.

**Q45. How did you prevent SQL injection?**  
All queries use parameter placeholders; LIKE wildcards are escaped; column names come from a fixed whitelist.

**Q46. What is CSV formula injection?**  
Cells starting with = + - @ may execute in Excel. Exports prefix such cells with an apostrophe.

**Q47. How do you validate uploads?**  
Extension, size, row limit, binary-content check, encoding fallback, parse errors, required-column check, numeric coercion.

**Q48. Why Streamlit and Plotly?**  
Streamlit builds Python dashboards quickly; Plotly gives interactive charts. Both are free and open source.

**Q49. List the dashboard pages.**  
Overview, Traffic Analysis, Dataset Upload, Intrusion Detection, Attack Classification, Security Alerts, Detection History, Model Performance, Reports, About.

**Q50. Where do dashboard numbers come from?**  
SQLite records, the live analysis result, and models/metadata.json written by training - nothing is hard-coded.

**Q51. How are model and preprocessing saved?**  
The whole fitted Pipeline is saved with joblib plus metadata.json (feature list, metrics, dataset, versions).

**Q52. What is in metadata.json and why?**  
Feature columns, class names, all model metrics, split info, dataset name/synthetic flag - the engine needs it to validate input and the dashboard to display performance.

**Q53. Can it analyse live traffic?**  
No. It analyses uploaded flow CSVs. Live use needs a flow extractor (CICFlowMeter/Zeek) producing the same feature names - future work.

**Q54. Why can't you feed a PCAP directly?**  
The model expects CIC-IDS2017 flow features; PCAPs must first be converted to flows with the same definitions, otherwise features mismatch.

**Q55. How did you test the project?**  
pytest: preprocessing, validation, metrics consistency, model round-trip, engine behaviour, database, alerts, reports, dashboard wiring.

**Q56. What hardware did you need?**  
CPU only; classical ML. The GPU is unused. SVM/KNN are capped on rows to stay fast.

**Q57. How would you deploy this?**  
Run Streamlit behind authentication/HTTPS, schedule retraining, monitor drift, and feed it flows from a sensor.

**Q58. What are the main limitations?**  
File-based; benchmark data; feature-name dependence; possible FP/FN; no authentication; rare classes.

**Q59. What would you improve next?**  
PCAP/live extraction, drift monitoring, SHAP explanations, cross-dataset evaluation, SIEM integration.

**Q60. What did you learn?**  
End-to-end ML engineering: leakage-safe preprocessing, honest evaluation for imbalanced security data, and building a tested application around a model.

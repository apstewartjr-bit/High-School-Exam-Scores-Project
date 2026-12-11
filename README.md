# High-School-Exam-Scores-Project

**Predicting High Exam Scores from Student Habits and Background**

One Sentence Summary: This repository holds an attempt to predict whether a student scores 70 or more on an exam, using logistic regression, random forests and boosted trees on the Kaggle "Student Performance Factors" dataset (https://www.kaggle.com/datasets/lainguyn123/student-performance-factors?resource=download), where I found that the exam score is almost an exact linear formula of the attributes, so a plain logistic regression does best and the dataset looks artificially generated.

**Overview**

The dataset gives 19 attributes for 6,607 students (study hours, attendance, previous scores, parental involvement, access to resources, motivation, school and family background, and so on) together with the numeric exam score. Its natural task is regression, but this project is classification, so I defined the classes myself: a student is "high" if the exam score is at least 70 and "not high" otherwise (about 25% of the students are "high"). The exam score itself is not used as a feature. I split the data into a development sample (80%) and a test sample (20%), compared six models (logistic regression, random forest and gradient-boosted trees, each with and without class weights) plus two baselines with 5-fold cross-validation repeated 3 times, and scored the chosen model once on the test sample. The chosen model, a plain logistic regression, reaches a cross-validated accuracy of 98.0% (ROC AUC 0.985) and 98.5% accuracy, ROC AUC 0.988 and F1 0.969 on the held-out test sample (20 errors among 1,322 students), compared with 75% accuracy for always answering "not high" and an AUC of 0.84 for the best single attribute (Attendance). Checking why a simple linear model beat the forests and boosted trees, I found that a linear regression predicts the exam score to within 1 point for 99.3% of the students (R-squared 0.98), which is far too exact for real exam data; the dataset therefore looks artificially generated, and the high accuracy says more about the dataset than about real students. The few unexplained errors are boundary cases (scores of 69 and 70) and about 0.7% of students with scores of 80 or more that no attribute explains. This is a Kaggle dataset but not a Kaggle competition, so there is no leaderboard, hidden test file or official score to compare against; the only comparison is with my own baselines.

**Data**

Size: 6,607 rows and 20 columns, about 627 KB. No duplicated rows and no ID column. 229 rows (3.5%) have a missing value in one of three categorical columns.
Instances (Train, Test, Validation Split): there is no Kaggle test file, so I split the single file with a stratified split (random seed 2026): 5,284 students for development and 1,322 for testing (24.6% "high" in both). Instead of one fixed validation sample, model selection used 5-fold cross-validation repeated 3 times (15 train/validation splits) on the development part.

**Preprocessing / Clean up**

I created the target high from Exam_Score and did not give Exam_Score to the models as a feature.
One Exam_Score is 101, impossible for a 0-100 score, so I removed that row (6,606 rows remain). All other numeric values are within valid ranges and all category spellings are consistent. I did not trim anything by quantiles.
Missing values (Teacher_Quality 78, Parental_Education_Level 90, Distance_from_Home 67 rows) are rare and equally frequent in both classes (3.7% vs 2.7% of students). I fill them in with the most common category inside the model pipeline, so the fill-in value is learned only from the training part of each split. Alternatives (adding "was missing" columns, or dropping incomplete training rows) gave the same results within 0.001 AUC.
The 8 categorical attributes with a natural order are encoded as ordered numbers (Low < Medium < High, Near < Moderate < Far, High School < College < Postgraduate) and the 5 two-valued ones as one 0/1 column each; one-hot encoding the ordered ones gave the same results. Numeric attributes are standardized. No log transform was needed (the numeric attributes are symmetric).
All of this happens inside a scikit-learn pipeline that is re-fit for every cross-validation split, so nothing leaks from validation or test data.
The data has no ID column, so each student is identified by the 0-based row number in the csv.

Most exam scores lie between 60 and 75, with a thin tail of high scores up to 101. The red line marks my cut-off of 70.

**Distribution of the exam score**

![image alt](https://github.com/apstewartjr-bit/High-School-Exam-Scores-Project/blob/8007552f2b0918909bd29efabd7a8810f8da9076/exam_score_distribution.png)

Among the numeric attributes, Attendance and Hours_Studied separate the two classes best: the median attendance is 92% for "high" students against 76% for the others, and the median study time is 24 hours against 19. Previous_Scores and Tutoring_Sessions show smaller shifts, and Sleep_Hours and Physical_Activity do not differ. (All comparison histograms are normalized and use the same bin edges for both classes.)

**Normalized histograms of the numeric attributes, by class**

![image alt](https://github.com/apstewartjr-bit/High-School-Exam-Scores-Project/blob/ce302e665b99876920f2940c60d295e6cffc4d23/histograms_by_class.png) 

For the ordered categorical attributes the share of "high" students rises steadily with the level, for example from 15% to 34% for Access_to_Resources and from 17% to 32% for Parental_Involvement; Distance_from_Home goes the other way (27% near, 17% far); School_Type and Gender make no difference. The dashed line is the overall share of "high" (about 25%) and n the number of students in each category.

Share of high-scoring students by category

**Problem Formulation**

Define:
Input / Output
Input: the 19 attributes (6 numeric, 8 ordered categorical, 5 two-valued).
Output: high (1 = exam score of 70 or more). The models output a probability, thresholded at 0.5.

Models
Always "not high": the trivial baseline.
Logistic regression on the single best attribute, Attendance: the best one-attribute baseline.
Logistic regression: a simple linear model.
Random forest (200 trees): robust on mixed tables.
Gradient-boosted trees (HistGradientBoostingClassifier from scikit-learn): usually the strongest method on tabular data.
Each of the last three was run with and without balanced class weights, because the classes are imbalanced (75/25).

Loss, Optimizer, other Hyperparameters.
Scikit-learn default settings for every model (logistic loss with up to 2,000 iterations; 200 trees for the forest); I did not tune hyperparameters.

**Training**

Difficulties:
The target had to be defined by me. The original target is a number, so I chose "score >= 70". Repeating the analysis for cut-offs of 66, 68, 72 and 74 gives the same picture for 66 to 72 (cross-validated AUC 0.996, 0.993, 0.985 and 0.959 for 66, 68, 70 and 72), while for 74 only 3.6% of the students are "high" and the AUC falls to 0.878.
The dataset is not a Kaggle competition, so there is no official test set or leaderboard score; I produced a predictions file for my own test sample instead.
Imbalanced classes (75/25): always answering "not high" is 75% accurate, so I used ROC AUC, F1 and the recall of each class and not only accuracy. Class weights did not change the AUC; they only moved errors between the classes.
A suspiciously good result. Logistic regression (AUC 0.985) beat the random forest (0.965) and boosted trees (0.973 to 0.974), which is unusual. A linear regression of Exam_Score on the attributes shows why: for the 99.3% of students with a score below 80 it predicts the score to within 1 point (R-squared 0.98, typical error 0.42 points), so the score is essentially a weighted sum of the attributes plus rounding. Real exam scores would not be this predictable, so the data looks artificially generated.
Unexplained high scores. 48 students have scores of 80 or more (up to 101); the linear model underpredicts them by 23 points on average, so the attributes do not explain them.

**Why 70 was chosen as the cutoff for "high" scores**

The original target, `Exam_Score`, is continuous, so I created the classification target myself, and the cut-off of 70 is a judgment call, not something the data defines. I chose 70 for three reasons: it is a conventional grade boundary on a 0-100 scale (the "C" line in many grading systems), so "70 or above" is easy to explain; it makes "high" a meaningful minority group, since scores average 67.2 (median 67, standard deviation 3.9), so 70 sits about 0.7 standard deviations above the mean and about 25% of students (1,624 of 6,606) are "high", whereas lower cut-offs make "high" close to average (66 gives 68% of students, 68 gives 45%) and higher cut-offs leave too few "high" students (72 gives 10%, 74 gives 3.5%) that are increasingly made up of a thin tail of unexplained scores of 80 or more; and, because the cut-off is a choice, I tested its effect by repeating the analysis at 66, 68, 72 and 74, where the conclusions hold for cut-offs from 66 to 72 (cross-validated AUC 0.996, 0.993, 0.985 and 0.959 for 66, 68, 70 and 72) and only weaken at 74 (AUC 0.878), as shown in the table under "Difficulties" in the Training section.

Linear regression of the exam score on the attributes (out-of-fold): most students lie on the diagonal, the scores of 80 or more do not

**Performance Comparison**

![image alt](https://github.com/apstewartjr-bit/High-School-Exam-Scores-Project/blob/6a3d13d8219a5107d7755ab3b9edd1dc79087f05/test_confusion_and_roc.png)

Key metrics: ROC AUC (headline), accuracy, F1 for the "high" class, and the recall of each class. There is no competition metric because there is no competition.
Development rows are means over the 15 cross-validation splits (the spread over splits is about 0.006 in AUC and 0.005 in accuracy); the last row is the one-time score on the untouched test sample.


On the test sample the bootstrap 95% intervals are 0.978 to 0.991 for accuracy, 0.977 to 0.997 for ROC AUC and 0.955 to 0.982 for F1. For comparison, on the same test sample always answering "not high" gives 0.754 accuracy, and logistic regression on Attendance alone gives 0.812 accuracy and 0.843 AUC. The confusion matrix shows 989 "not high" and 313 "high" students classified correctly, with 8 false positives and 12 false negatives.

Confusion matrix and ROC curve on the test sample

Where the errors come from: 15 of the 20 test errors are students who scored exactly 69 (predicted "high") or exactly 70 (predicted "not high"), i.e. within one point of the cut-off, and the other 5 are "high" students with scores of 78, 80, 80, 82 and 84 that the attributes cannot explain (all 4 test students with scores of 80 or more were missed). Removing the scores of 80 or more from the cross-validation raises accuracy from 98.0% to 98.8% and AUC from 0.985 to 0.998.

Permutation importance shows which attributes matter: shuffling Attendance costs about 0.24 AUC and Hours_Studied about 0.14, followed by Access_to_Resources, Previous_Scores, Parental_Involvement and Tutoring_Sessions (0.016 to 0.025 each); Sleep_Hours, School_Type and Gender cost nothing. The model is not just two attributes: Attendance and Hours_Studied alone give AUC 0.92, the top four 0.94 and all 19 attributes 0.985.

Permutation importance of the chosen model

**Conclusions**

A plain logistic regression predicts whether a student scores 70 or more with about 98% accuracy and ROC AUC 0.985 to 0.988 on held-out data, clearly better than always answering "not high" (75%) and than the best single attribute (AUC 0.84).
The result says more about the dataset than about students: the exam score is almost an exact linear formula of the attributes, so a linear model beats the forests and boosted trees, and I would not expect this accuracy on real exam data.
Attendance and Hours_Studied matter most; Access_to_Resources, Previous_Scores, Parental_Involvement and Tutoring_Sessions matter a little; Sleep_Hours, School_Type and Gender do not matter.
Almost all remaining errors are boundary cases (scores of 69 and 70) or unexplained scores of 80 or more.
The conclusions do not depend on how the missing values or the ordered categories are handled, nor on the choice of cut-off anywhere between 66 and 72.

**Future Work**

Model the exam score directly with regression, which the formula-like structure of the data suggests, and compare with the classification results.
Repeat the study on real exam data to check how much of this is specific to this generated dataset.
Find out where the 48 scores of 80 or more come from.
Tune the hyperparameters with nested cross-validation (the models here use default settings).

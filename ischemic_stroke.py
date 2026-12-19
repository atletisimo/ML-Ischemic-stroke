import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor



df=pd.read_csv("ischemic stroke.csv")

print(df.head())
print("Broj na redici x koloni",df.shape)
#Модел кој ќе предвидува дали пациентот ќе остане повеќе од 7 дена во болница

#Конверзија на датумите
df['Admission Time']=pd.to_datetime(df['Admission Time'],errors='coerce')
df['Discharge Time']=pd.to_datetime(df['Discharge Time'],errors='coerce')

 #LOS=Length of stay

#Креирање нова колона
df['LOS']=(df['Discharge Time']-df['Admission Time']).dt.total_seconds()/86400
df['Month']=df['Admission Time'].dt.month_name()
print(df['LOS'].head())
print(df['Month'].head())

#Проверка на missing и negative values
missing_los=df['LOS'].isnull().sum()
print(missing_los)
negative_los=df[df['LOS']<0]
print(len(negative_los))
long_stay = df[df['LOS'] > 60]
print(long_stay)
print(len(long_stay))

sns.histplot(df['LOS'],bins=30,kde=True)
plt.title("Distribution of LOS")
plt.xlabel("LOS")
plt.ylabel("Number of patients")
plt.show()

print("Gender distribution:")
print(df["Gender"].value_counts())

print("\nComorbidities distribution:")
print(df["Comorbidities"].value_counts())

gender_counts = df['Gender'].value_counts()

plt.bar(gender_counts.index, gender_counts.values)

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")
plt.show()


#Подготовка на податоците за ML

X=df[['Age','Gender','Comorbidities']]
y=df['LOS']

print("X:",X.head())
print("y:",y.head())

#Претварање на категориите во броеви
X = pd.get_dummies(X, columns=['Gender'], dtype=int)
print("X:",X.head())

#„Земи ја колоната Gender и претвори ги нејзините категории во посебни бинарни колони.“
# Pandas автоматски ги пронајде двете различни категории:
# - F
# - M
# И затоа создаде две колони:
# - Gender_F
# - Gender_M
# 2. Како ги додели вредностите 1 и 0?
# Правилото е едноставно:
# - 1 = Да, пациентот припаѓа во таа категорија.
# - 0 = Не, пациентот не припаѓа во таа категорија.

#со pd.get_dummies() користиме техника наречена One-Hot Encoding.

#Поделба на податоците на train и test

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("X_train:", x_train.shape)
print("X_test:", x_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

#Линеарна регресија
model=LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)


comparison = pd.DataFrame({
    'Actual LOS': y_test,
    'Predicted LOS': y_pred
})

print(comparison.head(10))

# 1. Regression – предвидува конкретен број
# Кај Regression, моделот се обидува да предвиди колку точно денови пациентот ќе остане во болница.
#
# На пример, му даваме:
# - Возраст: 67 години
# - Пол: Female
# - Коморбидитети: Да
# Моделот може да предвиди:
# ПРЕДВИДУВАЊЕ ОД REGRESSION МОДЕЛОТ
# 12.5 дена
# Моделот предвидува дека пациентот ќе остане приближно 12.5 дена во болница.
#
# Значи, резултатот е број (може да биде и децимален).
# 2. Classification – предвидува категорија
# Кај Classification, не бараме точен број денови, туку сакаме да знаеме во која група ќе припаѓа пациентот.
#
# На пример, ако дефинираме:
# - До 7 дена = Short Stay
# - Повеќе од 7 дена = Long Stay
# За истиот пациент, моделот може да предвиди:
# ПРЕДВИДУВАЊЕ ОД CLASSIFICATION МОДЕЛОТ
# Long Stay
# Пациентот се класифицира во категоријата долг престој.

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Linear Regression MAE:", mae)
print("Linear Regression RMSE:", rmse)
print("Linear Regression R2:", r2)

#
# Толкување на резултатите
# MAE
# 8.00 дена
#
# Во просек, моделот греши за околу 8 дена при предвидување на престојот.RMSE
# 10.35 дена
#
# Поголемата вредност од MAE укажува дека има и поголеми грешки кај некои пациенти.R²
# 0.112
#
# Моделот објаснува околу 11.2% од варијацијата во должината на болничкиот престој.


# Нашиот Linear Regression модел засега не покажува добри перформанси.
#
# Можни причини:
# - Врската меѓу возраста и LOS не е линеарна.
# - Полот и коморбидитетите можеби не се доволни за предвидување.
# - Може да постојат и други важни фактори што влијаат врз должината на престојот.



# CLASSIFICATION: Predicting whether LOS is more than 7 days

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# 1. Create target variable

df['LOS_Class'] = (df['LOS'] > 7).astype(int)

# 0 = Short Stay (7 days or less)
# 1 = Long Stay (more than 7 days)

print("Class distribution:")
print(df['LOS_Class'].value_counts())

print("\nClass distribution (%):")
print((df['LOS_Class'].value_counts(normalize=True) * 100).round(2))


# 2. Prepare data

x = df[['Age', 'Gender', 'Comorbidities']]

y = df['LOS_Class']

# Convert categorical Gender into numerical columns

x = pd.get_dummies(x, columns=['Gender'], dtype=int)

# Remove missing values and invalid LOS values

data = pd.concat([x, y, df['LOS']], axis=1)

data = data.dropna()

data = data[data['LOS'] >= 0]

x = data.drop(columns=['LOS_Class', 'LOS'])

y = data['LOS_Class'].astype(int)


# 3. Split data into training and testing sets

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining set:", x_train.shape)
print("Testing set:", x_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())


# 4. Define three ML models

models = {

    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        ))
    ]),

    'XGBoost': XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42,
        eval_metric='logloss'
    ),

    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )
}


# 5. Train and evaluate models

results = []

fig, axes = plt.subplots(3, 2, figsize=(14, 16))

for i, (name, model) in enumerate(models.items()):

    # Train model
    model.fit(x_train, y_train)

    # Predict classes and probabilities
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_test, y_prob)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # Save results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1-score': f1,
        'ROC-AUC': auc
    })

    # Plot Confusion Matrix
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Short Stay', 'Long Stay']
    ).plot(
        ax=axes[i, 0],
        cmap='Blues',
        colorbar=False
    )

    axes[i, 0].set_title(f'{name} - Confusion Matrix')

    # Plot ROC Curve
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob,
        ax=axes[i, 1],
        name=name
    )

    axes[i, 1].set_title(f'{name} - ROC Curve')

    # Classification Report
    print(f'\n{name}')
    print(classification_report(
        y_test,
        y_pred,
        target_names=['Short Stay', 'Long Stay'],
        zero_division=0
    ))

plt.tight_layout()
plt.show()


# 6. Compare all models

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.round(3).to_string(index=False))

# Метрика	Што покажува
# Accuracy	Колкав дел од сите пациенти се правилно класифицирани
# Precision	Колкав дел од предвидените Long Stay пациенти навистина останале над 7 дена
# Recall	Колкав дел од сите пациенти со престој над 7 дена моделот ги открил
# Specificity	Колкав дел од пациентите со престој до 7 дена правилно ги препознал
# F1-score	Баланс помеѓу Precision и Recall
# ROC-AUC	Способност на моделот да ги разликува двете класи

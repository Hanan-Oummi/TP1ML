#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib')


# In[2]:


import pandas as pd
data = pd.read_csv("transactions_TP2.csv")
data.head()
data.info()
data.shape


# In[3]:


manquantes = data.isnull().sum()
manquantes_percent = (manquantes/len(data))*100
manquantes_table = pd.DataFrame({"valeurs manquantes":manquantes, "Pourcentage":manquantes_percent})
manquantes_table = manquantes_table.sort_values(by = "Pourcentage", ascending = False)
manquantes_table


# In[4]:


nb_doublons = data["id_operation"].duplicated().sum()
print("Nombres des doublons:", nb_doublons)
data = data.drop_duplicates(subset = ["id_operation"])
print("Le nombre de lignes restantes est:", len(data))


# In[5]:


import matplotlib.pyplot as plt
import seaborn as sns
plt.subplot(1, 2, 1)
sns.histplot(data["montant_dh"], bins = 30)
plt.title("distribution des montants")
plt.xlabel("Montant")
plt.ylabel("fréquence")

plt.subplot(1, 2, 2)
sns.boxplot(x = data["montant_dh"])
plt.title("boxplot des montants")
plt.show()


# In[6]:


fraud_counts = data["fraude"].value_counts()
fraud_percent = data["fraude"].value_counts(normalize = True)*100
print(fraud_counts)
print(fraud_percent)
sns.countplot(x = data["fraude"])
plt.title("Répartition des opérations selon la fraudeé")
plt.xlabel("fraude")
plt.ylabel("Nombre d'opérations")
plt.show()


# In[7]:


X = data.drop(columns = ["id_operation", "id_client", "resultat_enquete", "fraude"])
y = data["fraude"]


# In[8]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


# In[9]:


print("Proportions dans y_train")
print(y_train.value_counts(normalize = True)*100)
print("Proportions dans y_test:")
print(y_test.value_counts(normalize = True)*100)


# In[10]:


numeric_features=[
    "montant_dh",
    "anciennete_mois",
    "nb_ops_24h",
    "heure"
]
categorical_features=[
    "canal",
    "appareil",
    "region",
    "international"
]


# In[11]:


from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
numeric_transformer = Pipeline(steps = [("imputer", SimpleImputer(strategy = "median")),("scaler", StandardScaler())])


# In[12]:


from sklearn.preprocessing import OneHotEncoder
categorical_transformer = Pipeline(steps = [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])


# In[13]:


from sklearn.compose import ColumnTransformer
preprocessor = ColumnTransformer(transformers=[("num", numeric_transformer, numeric_features),("cat", categorical_transformer, categorical_features)])
X_train_prepared = preprocessor.fit_transform(X_train)
X_test_prepared = preprocessor.transform(X_test)
print("groupe de référence:", X_train_prepared.shape)
print("groupe de vérification:", X_test_prepared.shape)


# In[14]:


from sklearn.preprocessing import RobustScaler
numeric_transformer_robust = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),("scaler", RobustScaler())])


# In[15]:


preprocessor_robust = ColumnTransformer(transformers=[("num", numeric_transformer_robust, numeric_features),("cat", categorical_transformer, categorical_features)])
X_train_robust = preprocessor_robust.fit_transform(X_train)
X_test_robust = preprocessor_robust.transform(X_test)


# In[16]:


scaler_standard = StandardScaler()
scaler_robust = RobustScaler()
scaler_standard.fit(X_train[["montant_dh"]])
scaler_robust.fit(X_train[["montant_dh"]])
montants = pd.DataFrame({"montant_dh":[X_train["montant_dh"].median(),X_train["montant_dh"].max()]})
comparaison = pd.DataFrame({
    "Montant original": montants["montant_dh"],
    "StandardScaler": scaler_standard.transform(montants).flatten(),
    "RobustScaler": scaler_robust.transform(montants).flatten()
        })
print(comparaison)



# In[17]:


Q1 = X_train["montant_dh"].quantile(0.25)
Q3 = X_train["montant_dh"].quantile(0.75)
IQR = Q3-Q1
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)


# In[18]:


borne_inf = Q1-1.5*IQR
borne_sup = Q3+1.5*IQR
outliers = X_train[(X_train["montant_dh"]<borne_inf)|(X_train["montant_dh"]>borne_sup)]
print("Borne inférieure:", borne_inf)
print("Borne supérieure:", borne_sup)
print("nombre de lignes concernées:", len(outliers))
print("quelque montant extremes:")
print(outliers[["montant_dh"]].head())


# In[19]:


import matplotlib.pyplot as plt
import seaborn as sns
X_train_copied = X_train.copy()
X_train_copied["montant_dh"] = X_train_copied["montant_dh"].clip(lower=borne_inf, upper = borne_sup)
plt.subplot(1, 2, 1)
sns.boxplot(y = X_train["montant_dh"])
plt.title("Montants extremes conservées")
plt.subplot(1, 2, 2)
sns.boxplot(y=X_train_copied["montant_dh"])
plt.title("montants extremes limitées")
plt.show()


# In[20]:


from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
scaler_minmax = MinMaxScaler()
scaler_standard = StandardScaler()
scaler_robust = RobustScaler()

X_train_minmax = scaler_minmax.fit_transform(X_train[["montant_dh"]])
X_test_minmax = scaler_minmax.transform(X_test[["montant_dh"]])


X_train_standard = scaler_standard.fit_transform(X_train[["montant_dh"]])
X_test_standard = scaler_standard.transform(X_test[["montant_dh"]])

X_train_robust = scaler_robust.fit_transform(X_train[["montant_dh"]])
X_test_robust = scaler_robust.transform(X_test[["montant_dh"]])


# In[21]:


montants_habituels = X_train[X_train["montant_dh"].between(borne_inf, borne_sup)]["montant_dh"].dropna().iloc[:3]
montant_eleve = X_train[X_train["montant_dh"]>borne_sup]["montant_dh"].dropna().iloc[:1]

echantillon=  pd.concat([montants_habituels, montant_eleve])

tableau_decomparaison = pd.DataFrame({
    "montant original": echantillon.values,
    "MinMaxScaler": scaler_minmax.transform(echantillon.to_frame()).flatten(),
    "StandardScaler": scaler_standard.transform(echantillon.to_frame()).flatten(),
    "RobustScaler": scaler_robust.transform(echantillon.to_frame()).flatten()
})
print(tableau_decomparaison)


# In[22]:


plt.subplot(1, 3, 1)
plt.hist(X_train_minmax, bins=30)
plt.title("MinMaxScaler")
plt.xlabel("Montant transformé")
plt.ylabel("Fréquence")

plt.subplot(1, 3, 2)
plt.hist(X_train_standard, bins=30)
plt.title("StandardScaler")
plt.xlabel("Montant transformé")
plt.ylabel("Fréquence")

plt.subplot(1, 3, 3)
plt.hist(X_train_robust, bins=30)
plt.title("RobustScaler")
plt.xlabel("Montant transformé")
plt.ylabel("Fréquence")

plt.tight_layout()
plt.show()


# In[23]:


from sklearn.preprocessing import MinMaxScaler
donne_reference = pd.DataFrame({
    "montant_dh":[100, 200, 300, 400, 500]
})
nouvelle_transaction = pd.DataFrame({
    "montant_dh":[600]
})
scaler = MinMaxScaler()
scaler.fit(donne_reference)
nouvelle_transaction_transforme = scaler.transform(nouvelle_transaction)
print("Nouvelle transaction transformé:")
print(nouvelle_transaction_transforme)


# In[24]:


effectifs = y_train.value_counts()
print("effectif de chaque classe:")
print(effectifs)
rapport = effectifs[0]/effectifs[1]
print("Rapport classe 0/ classe 1:", rapport)


# In[25]:


from imblearn.over_sampling import RandomOverSampler
print("Avant le suréchantillonnage:")
print(y_train.value_counts())
S = RandomOverSampler(random_state=42)
X_train_over, y_train_over = S.fit_resample(X_train, y_train)
print("Après suréchantillonnage:")
print(y_train_over.value_counts())


# In[26]:


from imblearn.under_sampling import RandomUnderSampler
U = RandomUnderSampler(random_state=42)
X_train_under, y_train_under = U.fit_resample( X_train, y_train)
print("Effectifs avant le sous-échantillonnage:")
print(y_train.value_counts())

print("Effectifs après le sous-échantillonnage:")
print(y_train_under.value_counts())

print("Nombre de ligne avant:", len(y_train))
print("Nombre de lignes conservés:", len(y_train_under))
print("Nombre de lignes supprimés:", len(y_train)-len(y_train_under))


# In[27]:


import numpy as np
from imblearn.over_sampling import SMOTE
X_exemple = np.array([
    [100, 2],
    [200, 4],
    [500, 8],
    [600, 10]
])
y_exemple = np.array([1, 1, 0, 0])
smote = SMOTE(sampling_strategy={1:4}, k_neighbors=1,random_state = 42)
X_syntetique, y_syntetique = smote.fit_resample(X_exemple, y_exemple)
print("observations après SMOTE")
print(X_syntetique)

print("classe après SMOTE:")
print(y_syntetique)


# In[28]:


tableau = pd.DataFrame({
    "avant réequilibrage": y_train.value_counts(),
    "Après RandomOverSampler": y_train_over.value_counts(),
    "Après RandomUnderSampler": y_train_under.value_counts()
})
tableau = tableau.sort_index()
print(tableau)


# In[33]:


from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
numeric_transforme_final = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),("scaler", RobustScaler())])
categorical_transforme_final = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
preprocess_final = ColumnTransformer(transformers=[("num", numeric_transforme_final, numeric_features),("cat", categorical_transforme_final, categorical_features)])


# In[35]:


X_train_final = preprocess_final.fit_transform(X_train)
X_test_final = preprocess_final.transform(X_test)
print("nombre de colonnes dans X_train_final:", X_train_final.shape[1])
print("nombre de colonnes dans X_test_final:", X_test_final.shape[1])


# In[36]:


import numpy as np
print("valeurs manquantes dans X_train_final:", np.isnan(X_train_final).sum())
print("valeurs manquantes dans X_test_final:", np.isnan(X_test_final).sum())


# In[37]:


nouvelle_operation = X_test.iloc[[0]].copy()
nouvelle_operation["canal"] = "__canal_inconnu__"
operation_prepare = preprocess_final.transform(nouvelle_operation)
print(operation_prepare)


# In[40]:


import joblib
import numpy as np
joblib.dump(preprocess_final, "preprocess_final.pkl")
preprocess_loaded = joblib.load("preprocess_final.pkl")
echantillon = X_test.iloc[[0]]
resultat = preprocess_loaded.transform(echantillon)
print(np.allclose(X_test_final[0:1], resultat))


# In[41]:


print("nombre de doublons retirés:", nb_doublons)


# In[47]:


print("valeurs manquantes dans X_train_final:", np.isnan(X_train_final).sum())
print("valeurs manquantes dans X_test_final:", np.isnan(X_test_final).sum())


# In[48]:


print("nombre de valeurs extremes:", len(outliers))


# In[49]:


print("avnt rééquilibrage:")
print(y_train.value_counts())

print("après RandomOverSampler:")
print(y_train_over.value_counts())

print("après RandomUnderSampler:")
print(y_train_under.value_counts())


# In[50]:


#bonus1
moyenne = X_train["montant_dh"].mean()
mediane = X_train["montant_dh"].median()
print("moyenne:", moyenne)
print("médiane:", mediane)


# In[ ]:





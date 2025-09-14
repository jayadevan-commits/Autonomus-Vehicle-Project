import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns
import matplotlib.pyplot as plt

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


df_peugot_1 = pd.read_csv("DATA\peugeot_207_01.csv", delimiter=';')
df_peugot_2 = pd.read_csv("DATA\peugeot_207_02.csv", delimiter=';')

df_corsa_1 = pd.read_csv("DATA\opel_corsa_01.csv", delimiter=';')
df_corsa_2 = pd.read_csv("DATA\opel_corsa_02.csv", delimiter=';')



df_new = pd.DataFrame(columns=list(df_corsa_1.columns))
print(df_new.head(5))

df_new = pd.concat([df_peugot_1, df_peugot_2, df_corsa_1, df_corsa_2], axis=0)
print(df_new.shape)
df_new.info()

df_new.describe()
df_new = df_new.fillna(0)

def process_col_values(df_new, col_name):
    col_list = list(df_new[col_name])
    processed_value = []
    for each_value in col_list:
        if each_value == 0:
            processed_value.append(0)
        elif type(each_value) == str:
            processed_value.append(float(each_value.replace(",",".")))
        else:
            processed_value.append(float(each_value))
    
    df_new[col_name] = processed_value

    
cols_to_change = ["AltitudeVariation", "VehicleSpeedInstantaneous", "VehicleSpeedAverage", "VehicleSpeedVariance", "VehicleSpeedVariation",
                 "LongitudinalAcceleration", "EngineLoad", "EngineRPM", "MassAirFlow", "VerticalAcceleration", "FuelConsumptionAverage"]

for col in cols_to_change:
    print(col)
    process_col_values(df_new, col)


df_new.info()
#df_new.to_csv('newcsv.csv') 



road_surf_unique = list(df_new["roadSurface"].unique())
traffic_unique = list(df_new["traffic"].unique())
drivingStyle_unique = list(df_new["drivingStyle"].unique())

print(road_surf_unique)
print(traffic_unique)
print(drivingStyle_unique)


final_list = []
final_list.extend(road_surf_unique)
final_list.extend(road_surf_unique)
final_list.extend(road_surf_unique)
print(final_list)
one_hot_encoding = pd.get_dummies(df_new[['roadSurface', "traffic", "drivingStyle"]])

one_hot_encoding['Target']= one_hot_encoding.values.tolist()
df_processed = df_new.drop(["roadSurface", "traffic", "drivingStyle"], axis = 1)
df_processed['Target'] = one_hot_encoding['Target']

from sklearn.utils import shuffle
df_processed = shuffle(df_processed)
x_train = df_processed.drop(['Target'], axis=1)
y_train = np.array(df_processed['Target'].values.tolist())
print(x_train.shape)
print(y_train.shape)


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x_train, y_train, test_size=0.2, random_state=1)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)



from sklearn import preprocessing

min_max_scaler = preprocessing.MinMaxScaler()
x_scaled = min_max_scaler.fit(X_train)

x_train_transformed = min_max_scaler.transform(X_train)
x_test_transformed = min_max_scaler.transform(X_test)


print(x_train_transformed.shape)
print(x_test_transformed.shape)



from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(random_state=1)
multi_target_forest = MultiOutputClassifier(forest, n_jobs=-1)
multi_target_forest.fit(x_train_transformed, y_train)

y_test_predicted = multi_target_forest.predict(x_test_transformed)

from sklearn.metrics import accuracy_score
score = accuracy_score(y_test, y_test_predicted)
print(score)
##########################
# SAVE- Model using pickle #
##########################
import pickle

# save
with open('model.pkl','wb') as f:
    pickle.dump(multi_target_forest,f)

from sklearn.metrics import confusion_matrix
y_testdat = y_test[:,[0,1,2]]
print(y_testdat)
y_testpreddat = y_test_predicted[:,[0,1,2]]
cm = confusion_matrix(y_testdat, y_testpreddat)
cm_df = pd.DataFrame(cm,
                     index = ['0','1','2'], 
                     columns = ['0','1','2'])

#Plotting the 3x3 confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(cm_df, annot=True)
plt.title('Confusion Matrix')
plt.ylabel('Actal Values')
plt.xlabel('Predicted Values')
plt.show()
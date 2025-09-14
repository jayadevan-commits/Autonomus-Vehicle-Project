##RELEVANT FEATURES FOR TRAFFIC PREDICTION BASED ON VISUAL ASSESSMENT
##
##VehicleSpeedAverage
##EngineCoolantTemperature
##EngineRPM
##FuelConsumptionAverage
##LongitudinalAcceleration
##VehicleSpeedVariance
##RELEVANT FEATURES FOR DRIVING STYLE PREDICTION BASED ON VISUAL ASSESSMENT
##
##VehicleSpeedAverage
##VehicleSpeedVariance
##FuelConsumptionAverage
##VerticalAcceleration
##LongitudinalAcceleration
##EngineRPM
##RELEVANT FEATURES FOR ROAD SURFACE CONDITION PREDICTION BASED ON VISUAL ASSESSMENT
##
##VehicleSpeedAverage
##EngineCoolantTemperature
##EngineRPM
##IntakeAirTemperature
##FuelConsumptionAverage
##ManifoldAbsolutePressure


# BASIC LIBRARIES
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix,plot_confusion_matrix
import pickle 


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

def process_col_values(df_new,col_name):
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
                 "LongitudinalAcceleration", "EngineLoad", "EngineCoolantTemperature", "ManifoldAbsolutePressure", "EngineRPM", "MassAirFlow","IntakeAirTemperature","VerticalAcceleration","FuelConsumptionAverage"]

for col in cols_to_change:
    print(col)
    process_col_values(df_new, col)


df_new.info()
#df_new.to_csv('newcsv.csv') 

X = df_new[["VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM", "FuelConsumptionAverage", "LongitudinalAcceleration", "VehicleSpeedVariance"]]
y =df_new["traffic"]
from sklearn.preprocessing import LabelEncoder
 
# Creating a instance of label Encoder.
le = LabelEncoder()
 
# Using .fit_transform function to fit label
# encoder and return encoded label
y = le.fit_transform(y)
 
#print(X)
print(X.shape)
print(X.head())
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.20, random_state=1)
from sklearn.ensemble import RandomForestClassifier
random_forest = RandomForestClassifier()
random_forest.fit(X_train, y_train)
y_pred_random = random_forest.predict(X_valid)
score_random = random_forest.score(X_valid, y_valid)
print(score_random)
# save the model 
filename = 'traffic_model.sav'
pickle.dump(random_forest, open(filename, 'wb')) 

# f2 = f1_score(y_valid, y_pred_random)
# print(f2)
report = classification_report(y_true=y_valid, y_pred=y_pred_random)
print(report)
plot_confusion_matrix(random_forest, X_valid, y_valid, cmap=plt.cm.Reds, normalize='true')
plt.show()
print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")


X = df_new[["VehicleSpeedAverage", "VehicleSpeedVariance", "FuelConsumptionAverage", "VerticalAcceleration", "LongitudinalAcceleration", "EngineRPM"]]
y =df_new["drivingStyle"]
from sklearn.preprocessing import LabelEncoder
 
# Creating a instance of label Encoder.
le = LabelEncoder()
 
# Using .fit_transform function to fit label
# encoder and return encoded label
y = le.fit_transform(y)
 
#print(X)
print(X.shape)
print(X.head())
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.20, random_state=1)
from sklearn.ensemble import RandomForestClassifier
random_forest = RandomForestClassifier()
random_forest.fit(X_train, y_train)
y_pred_random = random_forest.predict(X_valid)
score_random = random_forest.score(X_valid, y_valid)
print(score_random)
# save the model 
filename = 'driving_model.sav'
pickle.dump(random_forest, open(filename, 'wb')) 

# f2 = f1_score(y_valid, y_pred_random)
# print(f2)
report = classification_report(y_true=y_valid, y_pred=y_pred_random)
print(report)
plot_confusion_matrix(random_forest, X_valid, y_valid, cmap=plt.cm.Reds, normalize='true')
plt.show()
print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")


X = df_new[["VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM", "IntakeAirTemperature", "FuelConsumptionAverage", "ManifoldAbsolutePressure"]]
y =df_new["roadSurface"]
from sklearn.preprocessing import LabelEncoder
 
# Creating a instance of label Encoder.
le = LabelEncoder()
 
# Using .fit_transform function to fit label
# encoder and return encoded label
y = le.fit_transform(y)
 
#print(X)
print(X.shape)
print(X.head())
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.20, random_state=1)
from sklearn.ensemble import RandomForestClassifier
random_forest = RandomForestClassifier()
random_forest.fit(X_train, y_train)
y_pred_random = random_forest.predict(X_valid)
score_random = random_forest.score(X_valid, y_valid)
print(score_random)
# save the model 
filename = 'road_model.sav'
pickle.dump(random_forest, open(filename, 'wb')) 

# f2 = f1_score(y_valid, y_pred_random)
# print(f2)
report = classification_report(y_true=y_valid, y_pred=y_pred_random)
print(report)
plot_confusion_matrix(random_forest, X_valid, y_valid, cmap=plt.cm.Reds, normalize='true')
plt.show()
print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")

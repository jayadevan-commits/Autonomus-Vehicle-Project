import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix,plot_confusion_matrix
import pickle 

filename = 'traffic_model.sav'

# load the model from disk
loaded_model = pickle.load(open(filename, 'rb'))
#classifier = pickle.load(open(filename, 'rb'))
#X = df_new[["VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM", "FuelConsumptionAverage", "LongitudinalAcceleration", "VehicleSpeedVariance"]]

data = np.array([[1.079999932,78,751,13.66354275,1.8695,14.73925223]])
my_prediction = loaded_model.predict(data)
print(my_prediction)
Answer =''
# 0	28	802.5	0	0.0418	0
# 0	28	802.5	0	0.0713	0
# 0	29	798.5	0	0.0952	0
# 0	29	798.5	0	0.1136	0
# 0	29	804.5	0	0.1274	0
# 0	29	804.5	0	0.1396	0
# 0	29	800.5	0	0.1589	0
# 0	29	800	0	0.1951	0
# 0	29	800	0	0.2408	0
# 0	29	782	0	0.279	0
# 0	29	782	0	0.2873	0
# 0	29	804.5	169.9409027	0.3319	0
# 0	29	800	169.9409027	0.3903	0
# 0	29	800	170.6822815	0.4483	0
# 0	29	796	170.6822815	0.5168	0
# 0	29	796	170.6822815	0.5821	0
# 0	29	860	170.6822815	0.6752	0
# 0	29	860	170.6822815	0.7527	0
# 0	29	705.5	170.6822815	0.9187	0
# 0	29	705.5	170.6822815	0.989	0
# 0	29	841.5	144.8530121	0.9556	0

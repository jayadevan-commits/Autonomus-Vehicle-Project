import pandas as pd

import numpy as np
from flask import Flask,render_template,request
import pickle


app= Flask(__name__)
#model_traffic = pickle.load(open('traffic_model.sav','rb'))

@app.route('/')
def home() :
  return render_template("web.html")

@app.route('/web')
def Home():
  return render_template("web.html")

@app.route('/traffic')
def QualityTest():
  return render_template("traffic.html")

@app.route('/driverstyle')
def cm():
  return render_template("driverstyle.html")

@app.route('/roadsurface')
def dg():
  return render_template("roadsurface.html")

@app.route('/cm')
def About():
  return render_template("cm.html")

@app.route("/predict", methods = ["GET", "POST"])
def predict():
    if request.method == "POST":
        s1 = float(request.form['VehicleSpeedAverage'])
        s2 = float(request.form['EngineCoolantTemperature'])
        s3 = float(request.form['EngineRPM'])
        s4 = float(request.form['FuelConsumptionAverage'])
        s5 = float(request.form['LongitudinalAcceleration'])
        s6 = float(request.form['VehicleSpeedVariance'])
       

        filename = 'traffic_model.sav'

# load the model from disk
        loaded_model = pickle.load(open(filename, 'rb'))

        datas = np.array([[s1,s2,s3,s4,s5,s6]])
       # datas = np.reshape(datas, (1, -1))

        output = loaded_model.predict(datas)

        if output[0] == 1:           
            prediction = "Low Congestion"
        elif output[0] == 2:
           prediction = "Normal Congestion"
        else:
            prediction = "High Congestion"

        print(prediction)
        return render_template('traffic.html', prediction_text= "Traffic is {} Condition ".format(prediction))

@app.route("/predict1", methods = ["GET", "POST"])
def predict1():
    if request.method == "POST":
        s1 = float(request.form['VehicleSpeedAverage'])
        s2 = float(request.form['VehicleSpeedVariance'])
        s3 = float(request.form['FuelConsumptionAverage'])
        s4 = float(request.form['VerticalAcceleration'])
        s5 = float(request.form['LongitudinalAcceleration'])
        s6 = float(request.form['EngineRPM'])
       

        filename = 'driving_model.sav'

# load the model from disk
        loaded_model = pickle.load(open(filename, 'rb'))

        datas = np.array([[s1,s2,s3,s4,s5,s6]])
       # datas = np.reshape(datas, (1, -1))

        output = loaded_model.predict(datas)

        if output[0] == 1:           
            prediction = "Even Pace"
        else:
            prediction = "Aggressive"

        print(prediction)
        return render_template('driverstyle.html', prediction_text= "Drive Style is {}. ".format(prediction))

@app.route("/predict2", methods = ["GET", "POST"])
def predict2():
    if request.method == "POST":
        s1 = float(request.form['VehicleSpeedAverage'])
        s2 = float(request.form['EngineCoolantTemperature'])
        s3 = float(request.form['EngineRPM'])
        s4 = float(request.form['IntakeAirTemperature'])
        s5 = float(request.form['FuelConsumptionAverage'])
        s6 = float(request.form['ManifoldAbsolutePressure'])
       

        filename = 'road_model.sav'

# load the model from disk
        loaded_model = pickle.load(open(filename, 'rb'))

        datas = np.array([[s1,s2,s3,s4,s5,s6]])
       # datas = np.reshape(datas, (1, -1))

        output = loaded_model.predict(datas)

        if output[0] == 1:           
            prediction = "Smooth"
        elif output[0] == 2:
           prediction = "Uneven"
        else:
            prediction = "Full Of Holes"

        print(prediction)
        return render_template('roadsurface.html', prediction_text= "Road Surface is {} Condition ".format(prediction))


if __name__ == '__main__':
     app.run(debug = True,port=5000)

"""Application routes and form handling."""

from flask import Blueprint, render_template, request

from app.services.predictor import MODEL_CONFIG, ModelNotFoundError, predict


main = Blueprint("main", __name__)


@main.get("/")
@main.get("/web")
def home():
    return render_template("web.html")


@main.get("/traffic")
def traffic():
    return render_template("traffic.html")


@main.get("/driverstyle")
def driving_style():
    return render_template("driverstyle.html")


@main.get("/roadsurface")
def road_surface():
    return render_template("roadsurface.html")


@main.get("/cm")
def about():
    return render_template("cm.html")


def _predict_from_form(model_key: str, template_name: str):
    try:
        values = {name: float(request.form[name]) for name in MODEL_CONFIG[model_key]["features"]}
        prediction = predict(model_key, values)
    except (KeyError, ValueError):
        return render_template(template_name, error="Enter a valid number for every field."), 400
    except ModelNotFoundError as error:
        return render_template(template_name, error=str(error)), 503
    return render_template(template_name, prediction_text=prediction)


@main.post("/predict")
def predict_traffic():
    return _predict_from_form("traffic", "traffic.html")


@main.post("/predict1")
def predict_driving_style():
    return _predict_from_form("driving_style", "driverstyle.html")


@main.post("/predict2")
def predict_road_surface():
    return _predict_from_form("road_surface", "roadsurface.html")

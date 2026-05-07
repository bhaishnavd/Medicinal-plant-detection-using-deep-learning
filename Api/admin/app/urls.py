
from django.contrib import admin
from django.urls import path
from . import views

urlpatterns = [
    path('request/', view=views.request,name="request"),
]

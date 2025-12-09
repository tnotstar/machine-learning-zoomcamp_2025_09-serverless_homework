#!/usr/bin/bash

docker build -t hair-classifier .
docker run -it --rm -p 8080:8080 hair-classifier
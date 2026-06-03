# Basket Ball Scoring System

use this command below on terminal

removed sam, wasn't working well

Add 4 different end points for diffent tasks

curl -X POST http://127.0.0.1:8000/api/cv/detect   -F "file=@filename.mp4" (this  is for only detection)

curl -X POST http://127.0.0.1:8000/api/cv/detect-players   -F "file=@filename.mp4"(This is only for player tracking)

curl -X POST http://127.0.0.1:8000/api/cv/detect-shots -F "file=@filename.mp4"(This is pnly for tracking score)

curl -X POST http://127.0.0.1:8000/api/cv/detect-shots -F "file=@filename.mp4" -F"file=@filename.mp4"(This is  only for gobal tracking attempted using deepstort)

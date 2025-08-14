#!/bin/bash
step=$1
(($#!=1))&&echo "usage: $0 step"&&exit -1

mkdir -p output/eb4p5_turbo/checkpoint-$step/backup
mv output/eb4p5_turbo/checkpoint-$step/ema*  output/eb4p5_turbo/checkpoint-$step/backup

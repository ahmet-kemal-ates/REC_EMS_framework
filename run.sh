#!/bin/bash

source activate REC_EMS_framework
num_itr=7

# Define the two arrays for approach and simulation values
approaches=("hier" "self")
simulations=("offline" "online")

# Outer loop for the approaches
for simulation in "${simulations[@]}"
do
    # Inner loop for the simulations
    for approach in "${approaches[@]}"
    do
        for i in $(seq 2 $num_itr)
        do
            echo "Iteration $i for Approach: $approach and Simulation: $simulation"
            dir_name="test_${i}_${approach}_${simulation}"
            python3 main.py --save_dir result_MGs_Full \
                            --num_MGs $i \
                            --dynamic_dir $dir_name \
                            --approach $approach \
                            --simulation $simulation \
                            --execution 1
        done
    done
done
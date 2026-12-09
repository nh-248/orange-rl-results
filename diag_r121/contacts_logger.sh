#!/bin/bash
source /opt/ros/iron/setup.bash
B="$HOME/agri_ws/experiment_results/diag_r121"
stdbuf -oL gz topic -e /gazebo/default/physics/contacts 2>>"$B/logs/contacts.err" | python3 -u "$B/contact_filter.py" >> "$B/logs/contacts.txt"

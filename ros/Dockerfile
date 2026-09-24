FROM ros:humble-ros-base-jammy@sha256:1813d3c85d7f96ff7d3012d865204583255740182db5d0065f8f8cd029a83138
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-colcon-common-extensions ros-humble-tf-transformations python3-transforms3d
RUN python3 -m pip install --no-cache-dir numpy==1.26.4 transforms3d==0.4.2
COPY upstream/htnk-lab-Multi-USV-Benchmark-79e77ce/robot_model /ws/src/robot_model
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && cd /ws && colcon build --packages-select robot_model"
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && source /ws/install/setup.bash && python3 -c 'import robot_model.ideal_agent; import robot_model.posest2posevel'"
COPY bridge.py ros_smoke.py /checks/
WORKDIR /checks
CMD ["/bin/bash", "-c", "source /opt/ros/humble/setup.bash && source /ws/install/setup.bash && python3 /checks/ros_smoke.py"]

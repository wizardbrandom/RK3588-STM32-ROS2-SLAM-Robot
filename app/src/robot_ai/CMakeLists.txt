cmake_minimum_required(VERSION 3.10)
project(robot_ai)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

find_package(Threads REQUIRED)
option(ROBOT_AI_TEST_ONLY "Build CPU tests without installing any robot executables" OFF)

add_library(rknn_engine STATIC src/rknn_engine.cpp)
target_include_directories(rknn_engine PUBLIC include ${OpenCV_INCLUDE_DIRS})

add_library(yolo_postprocess STATIC src/yolo_postprocess.cpp)
target_include_directories(yolo_postprocess PUBLIC include)

add_library(detector STATIC src/object_detector_node.cpp)
target_link_libraries(detector rknn_engine yolo_postprocess Threads::Threads ${OpenCV_LIBRARIES})
ament_target_dependencies(detector rclcpp sensor_msgs vision_msgs cv_bridge)

if(NOT ROBOT_AI_TEST_ONLY)
  find_library(RKNN_LIB rknnrt /usr/lib REQUIRED)
  add_executable(object_detector_node src/main.cpp)
  target_link_libraries(object_detector_node detector rknn_engine ${RKNN_LIB})

  add_executable(obstacle_publisher src/keepout_publisher.cpp)
  ament_target_dependencies(obstacle_publisher rclcpp sensor_msgs vision_msgs)

  install(DIRECTORY model launch DESTINATION share/${PROJECT_NAME})
  install(TARGETS object_detector_node obstacle_publisher DESTINATION lib/${PROJECT_NAME})
endif()

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_image_pipeline test/test_image_pipeline.cpp)
  target_include_directories(test_image_pipeline PRIVATE include ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_image_pipeline Threads::Threads ${OpenCV_LIBRARIES})
  ament_add_gtest(test_detector test/test_detector.cpp TIMEOUT 20)
  target_link_libraries(test_detector detector)
endif()

ament_package()

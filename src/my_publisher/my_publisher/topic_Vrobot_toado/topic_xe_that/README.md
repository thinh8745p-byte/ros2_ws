# Topic xe_that

| Xe | `ROS_DOMAIN_ID` |
|---|---|
| xe1 | 58 |
| xe7 | 60 |

## Gửi

| Topic | Kiểu | data |
|---|---|---|
| `/xe_that/vrobot` | `std_msgs/msg/Float64MultiArray` | `[x_dot, y_dot, theta_dot]` |

## Nhận

| Topic | Kiểu | data |
|---|---|---|
| `/xe_that/pose_ban_do` | `std_msgs/msg/Float64MultiArray` | `[x, y, theta]` |

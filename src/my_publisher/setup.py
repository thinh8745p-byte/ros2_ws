from setuptools import find_packages, setup

package_name = 'my_publisher'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=[
        'setuptools',
        'matplotlib',
        'roboticstoolbox-python',
    ],
    zip_safe=True,
    maintainer='thinh',
    maintainer_email='thinh@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'minimal_publisher = my_publisher.minimal_publisher:main',
            'minimal_subscriber = my_publisher.minimal_subscriber:main',
            'arm_client1 = my_publisher.arm_client1:main',
            'arm_client2 = my_publisher.arm_client2:main',
            'arm_client3 = my_publisher.arm_client3:main',
            'thinh2 = my_publisher.thinh2:main',
            'thinh2_ve = my_publisher.thinh2_ve:main',
            'mobile_robot = my_publisher.mobile_robot:main',
            'mobile_robot_dht = my_publisher.mobile_robot:main',
            'mobile_robot_teleop = my_publisher.mobile_robot_dieukhienbanphim:main',
            'mobile_robot_dieukhienbanphim = my_publisher.mobile_robot_dieukhienbanphim:main',
            'mo_phong_phim = my_publisher.mo_phong_phim:main',
            'quy_dao_mobile = my_publisher.quy_dao_mobile:main',
            'quy_dao_mobile_thoi_gian = my_publisher.quy_dao_mobile_thoi_gian:main',
        ],
    },
)

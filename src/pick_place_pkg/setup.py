from setuptools import find_packages, setup

package_name = 'pick_place_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Rishika Goyal',
    maintainer_email='goyalrishika123@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
		'pick_and_place = pick_place_pkg.pickplace:main',
                'ik_pick_and_place = pick_place_pkg.pick_place:main',
        ],
    },
)

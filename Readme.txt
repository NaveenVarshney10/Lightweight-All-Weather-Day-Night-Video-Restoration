1. Install dependencies from requirements.txt
2. python setup.py develop --no_cuda_ext
3. For testing > python basicsr/test.py -opt All_Weather/Options/All_Weather_Test_Video_Restormer.yml --launcher none
4. After running the testing code the sample visual results of our model for RAIN, HAZE and SNOW for day and night will be saved in "results\Test_Restormer_Clips\visualization" 
5. Our model Checkpoint was kept in folder Checkpoint

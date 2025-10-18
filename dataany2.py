import seaborn as sns  
import numpy as np  
import matplotlib.pyplot as plt 

titanic = sns.load_dataset('titanic')
#plotting for age distribution...
sns.histplot(titanic['age'].dropna(),kde=False)
plt.title('Age Distribution')
plt.show()
# mean,median, mode,iqr of passenger..
print("Mean of Passenger age is:- ",titanic['age'].mean())
print("Median of Passenger age is:- ",titanic['age'].median())
print("Mode of Passenger age is:- ",titanic['age'].mode()[0])
iqr=titanic['age'].quantile(0.75)-titanic['age'].quantile(0.25)
print("IQR :- ",titanic['age'].quantile(0.75)-titanic['age'].quantile(0.25))
print("Detect outlier is :- ","(",titanic['age'].quantile(0.25)-1.5*iqr,",",titanic['age'].quantile(0.75)-1.5*iqr,")")
# plotting for uniform..
uniform=np.random.uniform(1,7,1000)
sns.histplot(uniform,kde=False)
plt.title("Uniform Distribution")
plt.show()

## generate 1000 samples from a binomial distribution n=20 p=0.5 . plot histogram compare with normal distribution..
binomial=np.random.binomial(20,0.5,1000)
# calculating mean=np 
# and variance sigma^2=npq
# mean=10 and variance=5
normal=np.random.normal(10,5,1000)

fig,axes=plt.subplots(1,2,figsize=(12,6))
sns.histplot(binomial,ax=axes[0],kde=False).set_title("Binomial Distribution ")
sns.histplot(normal,ax=axes[1],kde=False).set_title("Normal Distribution ")
plt.tight_layout()
plt.show()

# question 2:- use Iris dataset
iris=sns.load_dataset('iris')
print("Plotting distribution of sepal length:-")
sns.histplot(iris['sepal_length'].dropna(),kde=False).set_title("Sepal length Distribution")
plt.show()

# Skewness and Kurtosis..
from scipy.stats import skew , kurtosis
length=iris['sepal_length'].dropna()
print("Skewness:-",skew(length))
print("Kurtosis:- ",kurtosis(length))


print("shape interpret of skew :- ", skew(length))
# Skewness = 0.31
# Positive → right-skewed (tail on the right).
# Interpretation: Most flowers have smaller sepal lengths, but a few flowers have larger sepal lengths, stretching the tail to the right.
print("Shape interpret of kurtosis:- ",kurtosis(length))
# Kurtosis = -0.57
# Negative → light-tailed (platykurtic).
# This means the distribution has fewer extreme values than a normal distribution.
# Interpretation: The sepal lengths are fairly evenly spread around the mean, and there are less extreme values than in a perfect normal distribution.

 





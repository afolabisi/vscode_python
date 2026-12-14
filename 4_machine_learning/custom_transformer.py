import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MultiLabelBinarizer

class Topskills(BaseEstimator, TransformerMixin):
    def __init__(self, top_n=40):
        self.top_n = top_n
        
    def fit(self, X, y=None):
        skills_series = X["skills_list"] if isinstance(X, pd.DataFrame) else pd.Series(X)
        top_skills = skills_series.explode().value_counts().head(self.top_n).index.tolist()
        self.top_skills_ = sorted(top_skills)
        self.top_skills_set = set(self.top_skills_)
        self.mlb_ = MultiLabelBinarizer(classes= self.top_skills_)
        self.mlb.fit([self.top_skills_])
        return self
    
    def transform(self, X):
        skills_series = X['skills_list'] if isinstance(X, pd.DataFrame) else pd.Series(X)
        filtered = skills_series.apply(lambda s: [sk for sk in s if sk in self.top_skills_set_])
        return self.mlb_.transform(filtered)
    
    def get_feature_names(self, input_features=None):
        return np.array(self.top_skills_)
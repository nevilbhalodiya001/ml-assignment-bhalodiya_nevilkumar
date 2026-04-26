## B1. Problem Formulation

### (a) Formulating it as an ML Problem

**Target variable:** `items_sold` - the number of items sold per store per promotion event.

**Input features:**
- store stuff: `store_size`, `location_type`, `store_id`
- promotion info: `promotion_type` (flat discount, bogo, free gift, category offer, loyalty points)
- time-related: month, day of week, `is_weekend`, `is_festival`, year
- market context: `competition_density`
- engineered features: `is_month_end`, possibly interaction terms like store_size x promotion_type

**Type of problem:** This is a **supervised regression** problem. We're trying to predict a continuous numeric value (items sold) given some input features. It's not classification because we're not putting sales into categories - we want the actual count so we can compare promotions and plan inventory.

Regression makes sense here because the output has a natural ordering and magnitude (300 items sold is meaningfully more than 200), and the company needs precise numbers, not just "high vs low".

### (b) Why items_sold is better than total sales revenue

Revenue = items sold × price. The problem with using revenue as the target is that it mixes two things together: how well the promotion drove purchasing decisions AND what those items happened to cost. A flat discount on expensive jackets generates high revenue even with modest sales volume, while the same promotion on cheap accessories might drive 3x more units but less revenue.

So if we trained a model to predict revenue, it would learn to recommend promotions based on which products got discounted rather than which promotion actually changed customer behavior. That's not what the business wants to know.

`items_sold` isolates the actual customer response to the promotion - did people buy more because of it? That's the signal we care about.

**The broader principle this shows:** your target variable needs to directly measure the thing you're trying to influence, without confounding variables mixed in. Revenue is a proxy for customer response but it's a noisy one because it's also driven by pricing. This is a pretty common trap in real-world ML - picking a convenient metric to measure instead of the right one. Getting this wrong leads to models that optimize for the wrong thing entirely.

### (c) One global model vs store-specific approach

The issue with one global model is that it assumes all stores respond the same way to promotions. But the scenario says stores in different locations respond very differently - which means averaging over all 50 stores would produce something that's sort of okay for nobody and great for nobody.

For example, urban stores likely have customers with higher disposable income who respond to bogo deals differently than price-sensitive rural customers. A global model would blur these patterns.

**Better approach - train separate models per location type:**

Train 3 models: one for urban, one for semi-urban, one for rural. Each model only sees data from its location type so it learns patterns relevant to that context.

This way:
- the urban model learns that bogo works well there
- the rural model learns that flat discounts work better there
- you're not forcing one set of weights to represent fundamentally different customer bases

If you had more data per store you could go even further and do store-level models or use a hierarchical approach (where each store has its own parameters but they're regularized toward the group mean). That would be ideal but 3 location-type models is a good practical middle ground.


## B2. Data and EDA Strategy

### (a) Joining the tables and defining the grain

The four tables would be joined roughly like this:

- start with `transactions` as the base table (has store_id and date)
- left join `store_attributes` on `store_id` - this is a simple many-to-one join since each store has one set of attributes
- left join `promotions` on `store_id` + date (or month, depending on how granular the promotions table is)
- left join `calendar` on `transaction_date = date` to get is_weekend and is_festival

**Grain of the final dataset:** one row = one store on one day with a specific promotion active. So the key is (store_id, date, promotion_type).

**Aggregations before modelling:**

If daily data is too sparse (small stores might only have a few transactions per day), it makes sense to roll up to store-month level: sum items_sold per store per month, keep the main promotion for that month.

Other useful aggregations:
- rolling 3-month average of items_sold per store as a baseline feature (captures store momentum)
- month-over-month growth rate per store
- check for duplicate (store, date) rows and deduplicate before modelling

### (b) EDA before building the model

**1. Promotion type vs average items sold**

Bar chart with promotion_type on x-axis and mean items_sold on y-axis, with error bars.

Looking for: whether any one promotion is consistently better across all stores, and how much variance there is within each type. High variance means the effect is context-dependent (probably moderated by store size or location) which is useful to know before deciding on features and model type.

**2. Store size and location type vs items sold**

Side-by-side boxplots of items_sold grouped by store_size and location_type.

Looking for: whether large/urban stores have a much higher baseline (if so, we might need to log-transform the target or add store-level normalisation). Also checking if variance looks different between groups - heteroskedasticity would affect model choice.

**3. Monthly seasonality**

Line plot of mean items_sold per month across all stores, over the full date range.

Looking for: obvious seasonal peaks (festive months, end of year), year-over-year trends. If there's a strong trend we need to include year as a feature, otherwise the model might attribute temporal drift to the promotions instead.

**4. Correlation heatmap of numeric features**

Looking for: which numeric features correlate with items_sold (useful to keep), and which features correlate with each other (multicollinearity risk for linear models). If competition_density and location_type are heavily correlated for example, one of them might be redundant.

### (c) 80% of transactions have no promotion - handling the imbalance

If we include all those no-promotion records in training, the model will mostly learn what drives baseline sales and the promotional patterns get diluted. The model might just learn to predict the average and ignore promotion_type because it's absent in 80% of the training data.

**What to do:**

The simplest fix is to just restrict the dataset to rows where a promotion was active, since the business question is specifically "which promotion to deploy". The no-promotion rows don't help answer that question and including them creates noise.

If you do need the no-promotion baseline for comparison, you can:
- use sample weights so promotional rows count more during training
- build a separate baseline model on no-promotion data and then model the lift for each promotion type on top of it
- make sure cross-validation folds are stratified by whether a promotion was active so each fold has a representative mix

The lift approach is actually quite useful for interpretation too - it directly answers "how many extra items did this promotion generate" rather than just "how many items were sold total".


## B3. Model Evaluation and Deployment

### (a) Train-test split setup and evaluation metrics

**Setting up the split:**

With 3 years of monthly data across 50 stores that's about 36 months × 50 = 1800 store-month records. Sort by date and take the last 6 months (roughly 20%) as the test set. Everything before that is training.

The split point is a fixed date cutoff, not a random index. So if the data goes from Jan 2022 to Dec 2024, the test set might be Jul-Dec 2024.

**Why random split doesn't work:**

A random split would let the model train on Dec 2024 data and test on Jan 2022 data. That means the model saw future patterns during training that it wouldnt have access to in real deployment. The whole point of evaluation is to simulate how the model would perform on new unseen data - and in production, "new" always means a later time period. Random splits break this assumption and give you an overly optimistic accuracy estimate.

**Evaluation metrics:**

*RMSE* - root mean squared error, in units of items sold. Penalises large errors more heavily. Useful for understanding worst-case errors (like if the model is wildly wrong during a festival month).

*MAE* - mean absolute error, also in units of items sold. More interpretable for stakeholders: "on average we're off by X items per store per month". Less sensitive to occasional large errors than RMSE.

*MAPE* - mean absolute percentage error. Expresses error as a % of actual sales so you can fairly compare across stores of different sizes. A prediction error of 50 items means something very different for a store that sells 200 items vs one that sells 2000.

*Promotion ranking accuracy* - % of months where the model's top recommended promotion actually produced the most sales. This is the most directly relevant metric for the business goal. A model with decent RMSE but poor ranking accuracy is useless for the actual decision the company wants to make.


### (b) Feature importance - same store different recommendation in different months

**How to investigate:**

Use feature importances from the random forest to see which features matter most globally. Then use SHAP values (shapley additive explanations) to get per-prediction explanations - this shows how much each feature pushed the prediction up or down for a specific store-month.

For Store 12 December (loyalty points recommended) vs Store 12 March (flat discount recommended):
- generate a SHAP waterfall plot for each prediction
- compare how much `month`, `is_festival`, `is_month_end` etc are contributing differently in December vs March

**What the explanation probably looks like:**

In December, `is_festival` is likely 1 and the model has learned that loyalty points work better during festivals because customers are making multiple purchases and want to accumulate points. The month=12 feature itself also probably has a positive SHAP value for loyalty programs.

In March, there's no festival, customers are post-holiday and more price sensitive. The model has learned from historical data that flat discounts outperform in these conditions for stores of this size and location type.

**How to explain this to the marketing team:**

"The model is picking up on genuine seasonal differences in customer behavior. In December customers are in gift-buying mode and visiting more frequently, which makes a loyalty program attractive - they'll earn points across multiple visits. In March there's no seasonal boost so customers respond better to an immediate price reduction. We can validate this pattern by looking at our actual historical data for Store 12 - the numbers should show this pattern."

This makes it a business story rather than "the model said so". Grounding it in something the marketing team already knows (festive season behavior) builds trust in the recommendation.

### (c) End-to-end deployment

**Saving the model:**

Save the full sklearn pipeline (preprocessor + model) using `joblib.dump(pipe, 'promo_model_v1.pkl')`. Store it somewhere versioned - could be S3 with versioned keys or something like MLflow model registry. Keep a record of: training data cutoff date, list of features used, hyperparameters, test set RMSE/MAE. This is important for debugging later and for knowing when to retrain.

**Monthly scoring process:**

At the start of each month, run a scoring script:
1. pull store attributes and the upcoming month's calendar flags from source systems
2. construct 250 candidate rows: 50 stores × 5 promotion types
3. fill in the features for each row (month, year, is_weekend average for the month, is_festival flag, competition_density etc)
4. apply the same feature engineering steps (is_month_end, day_of_week etc) - these are baked into the saved pipeline so no extra work
5. call `pipe.predict()` on all 250 rows
6. for each store pick the promotion with the highest predicted items_sold
7. output a table: store_id | recommended_promotion | predicted_items_sold and share with marketing

**Monitoring for degradation:**

A few things to track monthly once actual results come in:

- *prediction error drift*: if MAE or RMSE starts increasing consistently (say >20% above the original test set baseline for 2 months in a row) that's a signal to investigate
- *data drift*: compare the distribution of input features (competition_density, store mix etc) between training data and current month. if they've shifted significantly the model's learned patterns may no longer apply. can use population stability index (PSI) for this
- *recommendation diversity*: if the model recommends the same promotion for all 50 stores for several months in a row, something is probably wrong
- *business outcome tracking*: ideally run an A/B test where some stores follow the recommendation and others use a different promotion. if the recommended promotion isnt consistently outperforming, the model needs retraining

Retrain quarterly by default using all historical data up to current month. Emergency retrain if any monitoring alert fires. Always validate the new model on the last 3 months before pushing it to production, and keep the previous model version on hand in case you need to roll back.

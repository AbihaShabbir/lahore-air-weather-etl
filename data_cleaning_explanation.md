# Data Cleaning Steps

In our Lahore Air Quality and Weather project, I understood that data cleaning is an important step because raw data may contain repeated records, missing values, or values stored in the wrong format. Before using the data for analysis, we need to make it more consistent and reliable.

First, the air-quality and weather data are converted from JSON into pandas DataFrames. Both datasets are joined using their timestamps so that the pollution readings match the weather readings for the same hour.

After merging, duplicate timestamps are removed. The value columns are also converted into numeric format so that calculations and analysis can be performed correctly.

Next, missing values are handled. Small gaps of up to three hours are filled using linear interpolation. This estimates a value between nearby available readings. Longer gaps are not filled in this way because estimating too much data could make the results less reliable.

Rows that still have missing values in important fields, such as PM2.5, PM10, or weather measurements, are removed. Finally, the cleaned records are checked using a Pydantic model. This model checks whether required fields are present and whether values follow the allowed rules. Invalid rows are rejected and saved separately with the reason.

After these steps, the valid data can be loaded into the SQLite database and used for exploratory data analysis (EDA).

## What I learned

I learned that cleaning is not just deleting empty values. It also means matching datasets correctly, removing duplicates, using suitable methods for small missing gaps, and checking that the data follows the expected rules. These steps help make the analysis more dependable.

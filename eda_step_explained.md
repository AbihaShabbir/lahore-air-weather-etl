# The EDA step in our Lahore air quality project

EDA means exploratory data analysis. It is the part where I look at the data to see what it can tell us. In our project this is done in `eda.py`.

## Where the data comes from

The script reads the data back from our SQLite database, not from the raw files. This way we analyse the same data that the pipeline actually loaded. It then adds the date, hour and month to each row, so we can group the data by time.

## One row per day

The readings are hourly, but the WHO guideline is for a 24-hour average. So I take the average PM2.5 and PM10 for each day and compare it with the WHO limit. If a day has fewer than 18 hourly readings, we leave it out, because its average might not represent the whole day.

## What we look at

- **Basic checks:** summary statistics and a count of missing values.
- **Distributions:** how often low and high pollution values occur.
- **Time patterns:** how PM2.5 changes by hour, by day and by month.
- **Weather:** how pollutants move with temperature, humidity, wind, pressure and rain.
- **WHO guideline:** how many days in each month were above the limit.

The script saves these as tables and eight charts in the `outputs/` folder. It also writes `findings.md`, where the numbers are calculated from the data instead of typed by hand.

## What we have to be careful about

A correlation only shows that two things move together. It does not prove that one causes the other. Also, our air quality values are modelled estimates (CAMS, through Open-Meteo), not readings from ground sensors in Lahore.

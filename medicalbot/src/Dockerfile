
FROM python:3.9-slim

# Set the working directory and copy in the container
WORKDIR /app

COPY . /app

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt



# Run the training script when the container launches
CMD ["python", "training_script.py"]

# If you want to run the inference script instead, use this CMD:
# CMD ["python", "inference_script.py"]

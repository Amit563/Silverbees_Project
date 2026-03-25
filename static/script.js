function predict(model){
    let day = document.getElementById("day").value;
    let month = document.getElementById("month").value;
    let year = document.getElementById("year").value;

    fetch(`/predict/${model}?day=${day}&month=${month}&year=${year}`)
    .then(res => res.json())
    .then(data => {
        document.getElementById("result").innerText =
            "Prediction: " + data.prediction + "%";
    });
}
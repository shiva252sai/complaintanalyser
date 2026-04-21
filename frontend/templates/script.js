async function analyzeComplaint() {
    const complaint = document.getElementById("complaint").value;

    const response = await fetch("http://127.0.0.1:5000/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ complaint: complaint })
    });

    const data = await response.json();

    document.getElementById("resultDept").innerText = data.department;
    document.getElementById("resultUrgency").innerText = data.urgency;
    document.getElementById("resultResolution").innerText = data.resolution_time;
}

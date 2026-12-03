/* =======================================================
   Snake Diversity Map — script.js
   ======================================================= */

import { initializeApp } from "https://www.gstatic.com/firebasejs/10.14.1/firebase-app.js";
import { getDatabase, ref, onValue, push } from "https://www.gstatic.com/firebasejs/10.14.1/firebase-database.js";
import { reviewProvinces } from "./review-provinces.js";

const snakeCandidates = new Map([
    ["reticulated python", "Reticulated python (Malayopython reticulatus)"],
    ["yellow-lipped sea krait", "Yellow-lipped sea krait (Laticauda colubrina)"],
    ["Philippine cobra", "Philippine cobra (Naja philippinensis)"],
    ["Samar cobra", "Samar cobra (Naja samarensis)"]
]);

let snakeClassifierPromise;

async function identifySnakePhoto(photo) {
    if (!snakeClassifierPromise) {
        snakeClassifierPromise = (async () => {
            const { pipeline, env } = await import(
                "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2"
            );
            env.allowLocalModels = false;
            env.backends.onnx.wasm.numThreads = 1;

            return pipeline(
                "zero-shot-image-classification",
                "Xenova/clip-vit-base-patch32",
                { device: "wasm", dtype: "q8" }
            );
        })().catch(error => {
            snakeClassifierPromise = undefined;
            throw error;
        });
    }

    const classifier = await snakeClassifierPromise;
    const labels = [...snakeCandidates.keys(), "another snake species", "no snake"];
    const [first, second] = await classifier(photo, labels);

    if (!first || !second || first.score < 0.85 ||
        first.score - second.score < 0.30) {
        return null;
    }
    return snakeCandidates.get(first.label) ?? null;
}

async function suggestSpecies(photo) {
    let timer;
    try {
        return await Promise.race([
            identifySnakePhoto(photo),
            new Promise(resolve => {
                timer = setTimeout(() => resolve(null), 30000);
            })
        ]);
    } catch (error) {
        console.warn("Photo suggestion unavailable", error);
        return null;
    } finally {
        clearTimeout(timer);
    }
}

function sightingTitle(sighting) {
    if (sighting.species) return sighting.species;
    if (sighting.suggestedSpecies) {
        return `Uploader did not give a species name, this is likely: ${sighting.suggestedSpecies}.`;
    }
    return "Unidentified snake";
}

const app = initializeApp({
    projectId: "slither-ph",
    appId: "1:143643881050:web:43e11fddc0399c1bf77263",
    databaseURL: "https://slither-ph-default-rtdb.asia-southeast1.firebasedatabase.app"
});
const database = getDatabase(app);
const simulation = new URLSearchParams(location.search).get("simulation") === "1";
const reports = ref(database, simulation ? "reviewTestSubmissions" : "sightings");
const syncStatus = document.getElementById("syncStatus");
let connected = false;
let saving = false;

/* ---------- Map setup ---------- */

const map = L.map("map").setView([12.8797, 121.7740], 6);

L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright">' +
        "OpenStreetMap</a> contributors",
    maxZoom: 19
}).addTo(map);

const markersLayer = L.layerGroup().addTo(map);

/* ---------- Data ---------- */

let sightings = [];

/* ---------- Marker icons ---------- */

function makeIcon(verified) {
    return L.divIcon({
        className: "",
        html: `<div class="${
            verified ? "verified-pin" : "unverified-pin"
        }"></div>`,
        iconSize: verified ? [16, 16] : [14, 14],
        iconAnchor: verified ? [8, 8] : [7, 7]
    });
}

function renderMarkers() {
    markersLayer.clearLayers();

    if (simulation) {
        for (const [province, coordinates] of reviewProvinces) {
            const count = provinceSightings(province).length;
            if (!count) continue;
            const marker = L.marker(coordinates, { icon: makeIcon(false) });
            marker.bindTooltip(`${province}: ${count} test sightings`);
            marker.on("click", () => showProvince(province));
            marker.addTo(markersLayer);
        }
        return;
    }

    sightings.forEach((sighting, index) => {
        if (
            typeof sighting.lat !== "number" ||
            typeof sighting.lng !== "number"
        ) {
            return;
        }

        const marker = L.marker(
            [sighting.lat, sighting.lng],
            { icon: makeIcon(sighting.verified) }
        );

        marker.on("click", () => showInfoPanel(index));
        marker.addTo(markersLayer);
    });
}

/* ---------- Info panel ---------- */

const infoPanel = document.getElementById("infoPanel");
const snakeImage = document.getElementById("snakeImage");
const snakeName = document.getElementById("snakeName");
const snakeVerifiedBadge = document.getElementById("snakeVerifiedBadge");
const snakeRegion = document.getElementById("snakeRegion");
const snakeUploader = document.getElementById("snakeUploader");
const snakeDate = document.getElementById("snakeDate");

const snakeFamily = document.getElementById("snakeFamily");
const snakeVenom = document.getElementById("snakeVenom");
const snakeStatus = document.getElementById("snakeStatus");


let currentPanelIdx = null;
let selectedProvince = "";
const provinceSelect = document.getElementById("provinceSightings");
const provinceSelectLabel = document.getElementById("provinceSightingsLabel");

function provinceSightings(province) {
    const label = `${province}, Philippines (approximate center)`;
    return sightings.filter(sighting => sighting.locationLabel === label);
}

function showProvince(province, preferredId) {
    selectedProvince = province;
    const entries = provinceSightings(province);
    provinceSelect.replaceChildren();
    for (const entry of entries) {
        const status = entry.verified ? "Verified" : "Unverified";
        provinceSelect.add(new Option(`${sightingTitle(entry)} · ${status} · ${entry.date}`, entry.id));
    }
    provinceSelect.hidden = provinceSelectLabel.hidden = entries.length === 0;
    provinceSelectLabel.textContent = `${province}: ${entries.length} test sightings. Choose a record.`;
    if (entries.some(entry => entry.id === preferredId)) provinceSelect.value = preferredId;
    showInfoPanel(sightings.findIndex(sighting => sighting.id === provinceSelect.value));
}

provinceSelect.addEventListener("change", () => {
    showInfoPanel(sightings.findIndex(sighting => sighting.id === provinceSelect.value));
});

snakeImage.addEventListener("error", () => {
    snakeImage.style.display = "none";
});

function showInfoPanel(index) {
    const sighting = sightings[index];

    if (!sighting) return;

    currentPanelIdx = index;

    const image = secureImageUrl(sighting.image) ||
        (typeof sighting.image === "string" && sighting.image.startsWith("data:image/jpeg;base64,")
            ? sighting.image : null);
    if (image) {
        snakeImage.src = image;
        snakeImage.style.display = "block";
    } else {
        snakeImage.style.display = "none";
    }

    snakeName.textContent = sightingTitle(sighting);
    if (!sighting.species && sighting.suggestedSpecies) {
        snakeName.textContent += " (AI suggestion)";
    }

    snakeVerifiedBadge.textContent = sighting.verified ? "Verified" : "Unverified";
    if (simulation) snakeVerifiedBadge.textContent += " (simulation)";
    snakeVerifiedBadge.style.display = "inline-block";
    snakeVerifiedBadge.style.backgroundColor = sighting.verified ? "" : "#785223";

    snakeRegion.textContent = sighting.locationLabel
        ? `Location: ${sighting.locationLabel}`
        : `Location: ${sighting.lat.toFixed(4)}, ${sighting.lng.toFixed(4)}`;

    snakeFamily.textContent = "";
    snakeVenom.textContent = "";
    snakeStatus.textContent = "";

    snakeUploader.textContent = sighting.uploader
        ? `Uploaded by: ${sighting.uploader}`
        : "";

    snakeDate.textContent = sighting.date
        ? `Date: ${sighting.date}`
        : "";


}

function clearInfoPanel() {
    currentPanelIdx = null;
    selectedProvince = "";
    provinceSelect.hidden = provinceSelectLabel.hidden = true;
    snakeName.textContent = "Click a marker";
    snakeVerifiedBadge.style.display = "none";
    snakeImage.style.display = "none";
    snakeRegion.textContent = "";
    snakeUploader.textContent = "";
    snakeDate.textContent = "";
}

document
    .getElementById("closeInfoPanel")
    .addEventListener("click", clearInfoPanel);

/* ---------- Add Sighting modal ---------- */

const modalOverlay = document.getElementById("modalOverlay");
const sightingForm = document.getElementById("sightingForm");
const formError = document.getElementById("formError");

document
    .getElementById("addSightingBtn")
    .addEventListener("click", openModal);

document
    .getElementById("closeModalBtn")
    .addEventListener("click", closeModal);

modalOverlay.addEventListener("click", (event) => {
    if (event.target === modalOverlay) {
        closeModal();
    }
});

function openModal() {
    modalOverlay.classList.add("open");

    document.getElementById("uploadDate").value =
        new Date().toISOString().slice(0, 10);

    if (simulation) return;
    if (countryCache.length === 0) {
        loadCountries();
    } else if (countrySelect.value && !stateSelect.value) {
        loadStates(countrySelect.value);
    }
}

function closeModal() {
    if (saving) return;
    modalOverlay.classList.remove("open");
    sightingForm.reset();
    updatePhotoPreview();
    formError.textContent = "";
    geocodeStatus.textContent = "";

    if (!simulation) resetLocationDropdowns();
}

/* ---------- Image upload ---------- */

const photoInput = document.getElementById("sightingImage");
const photoLink = document.getElementById("sightingImageUrl");
const imagePreview = document.getElementById("imagePreview");
let previewUrl;

function secureImageUrl(value) {
    if (typeof value !== "string" || !value.trim()) return null;
    try {
        const url = new URL(value.trim());
        if (url.protocol === "https:" && !url.username && !url.password && url.href.length <= 2048) {
            return url.href;
        }
    } catch {
        return null;
    }
    return null;
}

function updatePhotoPreview() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const file = photoInput.files[0];
    previewUrl = file ? URL.createObjectURL(file) : null;
    const source = previewUrl || secureImageUrl(photoLink.value);
    imagePreview.style.display = source ? "block" : "none";
    if (source) imagePreview.src = source;
    else imagePreview.removeAttribute("src");
}

photoInput.addEventListener("change", () => {
    if (photoInput.files.length) photoLink.value = "";
    updatePhotoPreview();
});

photoLink.addEventListener("input", () => {
    if (photoLink.value.trim()) photoInput.value = "";
    updatePhotoPreview();
});

imagePreview.addEventListener("error", () => {
    imagePreview.style.display = "none";
});

async function resolvePhotoLink(input) {
    const url = secureImageUrl(input);
    if (!url) throw new Error("Paste a public HTTPS link to the image itself.");

    const image = new Image();
    image.referrerPolicy = "no-referrer";
    image.src = url;
    let timer;
    try {
        await Promise.race([
            image.decode(),
            new Promise((_, reject) => {
                timer = setTimeout(() => reject(new Error("Image link timed out.")), 8000);
            })
        ]);
        return url;
    } catch {
        throw new Error("This link did not load as an image. Try another link or upload the file.");
    } finally {
        clearTimeout(timer);
    }
}

async function preparePhoto(file) {
    if (!file) return null;
    const image = await createImageBitmap(file);
    const scale = Math.min(1, 640 / Math.max(image.width, image.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    image.close();
    const data = canvas.toDataURL("image/jpeg", 0.65);
    if (data.length > 400000) throw new Error("Choose a smaller photo.");
    return data;
}

/* =======================================================
   Location: Country -> Province/State
   No city selection is required.
   ======================================================= */

const countrySelect = document.getElementById("countrySelect");
const stateSelect = document.getElementById("stateSelect");
const geocodeStatus = document.getElementById("geocodeStatus");
const simulationProvince = document.getElementById("simulationProvince");

if (simulation) {
    document.getElementById("simulationNotice").hidden = false;
    document.getElementById("locationToggle").hidden = true;
    document.getElementById("locationSearchBlock").hidden = true;
    document.getElementById("simulationLocation").hidden = false;
    document.getElementById("uploaderFields").hidden = true;
    document.getElementById("uploaderName").required = false;
    document.getElementById("exportDataBtn").hidden = true;
    document.getElementById("sightingSpecies").placeholder = "Optional sample species name";
    document.getElementById("submissionHint").textContent = "Practice submissions appear as unverified test sightings.";
    const sampleButton = document.getElementById("useReviewPhoto");
    sampleButton.hidden = false;
    sampleButton.addEventListener("click", () => {
        photoInput.value = "";
        photoLink.value = new URL("./review-sample.png", location.href).href;
        updatePhotoPreview();
    });
    for (const province of reviewProvinces.keys()) {
        simulationProvince.add(new Option(province, province));
    }
}

const locationSearchBlock = document.getElementById(
    "locationSearchBlock"
);

const locationManualBlock = document.getElementById(
    "locationManualBlock"
);

let countryCache = [];

let resolvedLat = null;
let resolvedLng = null;
let resolvedLabel = "";

let locationRequest = 0;
let statesRequest = 0;

function clearResolvedLocation() {
    locationRequest++;

    resolvedLat = null;
    resolvedLng = null;
    resolvedLabel = "";

    geocodeStatus.textContent = "";
}

/* ---------- Location mode toggle ---------- */

document.querySelectorAll('input[name="locMode"]').forEach((radio) => {
    radio.addEventListener("change", (event) => {
        if (event.target.value === "manual") {
            locationSearchBlock.style.display = "none";
            locationManualBlock.style.display = "block";
        } else {
            locationSearchBlock.style.display = "block";
            locationManualBlock.style.display = "none";
        }
    });
});

/* ---------- Load countries ---------- */

async function loadCountries() {
    countrySelect.innerHTML =
        '<option value="">Loading countries...</option>';

    try {
        const response = await fetch(
            "https://countriesnow.space/api/v0.1/countries/positions"
        );

        const data = await response.json();

        countryCache = data.data || [];

        countrySelect.innerHTML =
            '<option value="">Select country...</option>';

        countryCache
            .sort((a, b) => a.name.localeCompare(b.name))
            .forEach((country) => {
                const option = document.createElement("option");

                option.value = country.name;
                option.textContent = country.name;

                if (country.name === "Philippines") {
                    option.selected = true;
                }

                countrySelect.appendChild(option);
            });

        if (countrySelect.value === "Philippines") {
            loadStates("Philippines");
        }
    } catch (error) {
        countrySelect.innerHTML =
            '<option value="">Could not load countries</option>';

        console.error(error);
    }
}

/* ---------- Country selection ---------- */

countrySelect.addEventListener("change", () => {
    const country = countrySelect.value;

    clearResolvedLocation();
    statesRequest++;

    stateSelect.innerHTML =
        '<option value="">Select province/state...</option>';

    stateSelect.disabled = true;

    if (country) {
        loadStates(country);
    }
});

/* ---------- Load provinces/states ---------- */

async function loadStates(country) {
    const request = ++statesRequest;

    clearResolvedLocation();

    stateSelect.innerHTML =
        '<option value="">Loading...</option>';

    stateSelect.disabled = true;

    try {
        const response = await fetch(
            "https://countriesnow.space/api/v0.1/countries/states",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ country })
            }
        );

        const data = await response.json();

        if (
            request !== statesRequest ||
            country !== countrySelect.value
        ) {
            return;
        }

        const states = (data.data && data.data.states) || [];

        stateSelect.innerHTML =
            '<option value="">Select province/state...</option>';

        states.forEach((state) => {
            const option = document.createElement("option");

            option.value = state.name;
            option.textContent = state.name;

            stateSelect.appendChild(option);
        });

        stateSelect.disabled = false;
    } catch (error) {
        if (request !== statesRequest) return;

        stateSelect.innerHTML =
            '<option value="">Could not load states</option>';

        console.error(error);
    }
}

/* ---------- Automatically locate the selected state ---------- */

stateSelect.addEventListener("change", geocodeSelection);

async function geocodeSelection() {
    clearResolvedLocation();

    const country = countrySelect.value;
    const state = stateSelect.value;

    if (!country || !state) return;

    const request = locationRequest;

    geocodeStatus.textContent =
        "Locating province/state center...";

    try {
        const params = new URLSearchParams({
            format: "json",
            limit: "1",
            state,
            country
        });

        const response = await fetch(
            `https://nominatim.openstreetmap.org/search?${params}`
        );

        if (!response.ok) {
            throw new Error("Location lookup failed");
        }

        const data = await response.json();

        // Ignore results from a previous selection.
        if (request !== locationRequest) return;

        const place = data && data[0];

        if (!place) {
            geocodeStatus.textContent =
                "Couldn't locate this province/state. " +
                "Select it again to retry or enter coordinates manually.";
            return;
        }

        // Approximate center: midpoint of the state's geographic bounds.
        const bounds = (place.boundingbox || []).map(Number);

        const hasBounds =
            bounds.length === 4 &&
            bounds.every(Number.isFinite);

        const lat = hasBounds
            ? (bounds[0] + bounds[1]) / 2
            : parseFloat(place.lat);

        let lng = hasBounds
            ? (bounds[2] + bounds[3]) / 2
            : parseFloat(place.lon);

        if (hasBounds && bounds[2] > bounds[3]) {
            lng = ((lng + 540) % 360) - 180;
        }

        if (
            !Number.isFinite(lat) ||
            !Number.isFinite(lng) ||
            Math.abs(lat) > 90 ||
            Math.abs(lng) > 180
        ) {
            throw new Error("Invalid location coordinates");
        }

        resolvedLat = lat;
        resolvedLng = lng;
        resolvedLabel =
            `${state}, ${country} (approximate center)`;

        geocodeStatus.textContent =
            `Province/state center: ${lat.toFixed(4)}, ${lng.toFixed(4)}`;
    } catch (error) {
        if (request !== locationRequest) return;

        geocodeStatus.textContent =
            "Location lookup failed — select the province/state " +
            "again or enter coordinates manually.";

        console.error(error);
    }
}

/* ---------- Reset location fields ---------- */

function resetLocationDropdowns() {
    statesRequest++;
    clearResolvedLocation();

    stateSelect.innerHTML =
        '<option value="">Select province/state...</option>';

    stateSelect.disabled = true;

    resolvedLat = null;
    resolvedLng = null;
    resolvedLabel = "";

    document.querySelector(
        'input[name="locMode"][value="search"]'
    ).checked = true;

    locationSearchBlock.style.display = "block";
    locationManualBlock.style.display = "none";
}

/* ---------- Submit sighting ---------- */

sightingForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (saving) return;
    if (!connected) {
        formError.textContent = "Waiting for a database connection. Please try again shortly.";
        return;
    }

    formError.textContent = "";

    const species = document
        .getElementById("sightingSpecies")
        .value.trim();

    const uploader = simulation ? "Reviewer test" : document
        .getElementById("uploaderName")
        .value.trim();

    const date = document.getElementById("uploadDate").value;

    const locMode = document.querySelector(
        'input[name="locMode"]:checked'
    ).value;

    let lat;
    let lng;
    let label;

    if (simulation) {
        const province = simulationProvince.value;
        const coordinates = reviewProvinces.get(province);
        if (!coordinates) {
            formError.textContent = "Choose a province.";
            return;
        }
        [lat, lng] = coordinates;
        label = `${province}, Philippines (approximate center)`;
    } else if (locMode === "manual") {
        lat = parseFloat(
            document.getElementById("manualLat").value
        );

        lng = parseFloat(
            document.getElementById("manualLng").value
        );

        label = !isNaN(lat) && !isNaN(lng)
            ? `${lat.toFixed(4)}, ${lng.toFixed(4)}`
            : "";

        if (isNaN(lat) || isNaN(lng)) {
            formError.textContent =
                "Please enter valid latitude and longitude.";
            return;
        }
    } else {
        if (resolvedLat === null || resolvedLng === null) {
            formError.textContent =
                "Please select a country and province/state, " +
                "then wait for its center to be located.";
            return;
        }

        lat = resolvedLat;
        lng = resolvedLng;
        label = resolvedLabel;
    }

    if (!uploader || !date) {
        formError.textContent =
            "Please fill in all required fields.";
        return;
    }

    if (Math.abs(lat) > 90 || Math.abs(lng) > 180) {
        formError.textContent = "Enter a latitude from −90 to 90 and longitude from −180 to 180.";
        return;
    }
    const submit = document.getElementById("submitSightingBtn");
    saving = true;
    submit.disabled = true;
    submit.textContent = "Saving…";
    let preparingImage = true;
    try {
        const link = photoLink.value.trim();
        const image = link ? await resolvePhotoLink(link) : await preparePhoto(photoInput.files[0]);
        preparingImage = false;
        let suggestedSpecies = null;
        if (!simulation && !species && image && !link) {
            submit.textContent = "Checking photo...";
            suggestedSpecies = await suggestSpecies(image);
        }

        const report = {
            species, uploader, date, lat, lng,
            locationLabel: label, image, verified: false
        };
        if (simulation) report.synthetic = true;
        if (suggestedSpecies) report.suggestedSpecies = suggestedSpecies;

        submit.textContent = "Saving...";
        const saved = await push(reports, report);

        if (simulation) {
            showProvince(simulationProvince.value, saved.key);
        } else if (!species) {
            alert(suggestedSpecies
                ? `AI suggestion (unverified)\n\n${sightingTitle(report)}`
                : "Sighting saved as Unidentified snake.");
        }
    } catch (error) {
        console.error(error);
        formError.textContent = preparingImage && photoLink.value.trim()
            ? error.message
            : "Could not save. Check your connection, photo format, and database rules.";
        return;
    } finally {
        saving = false;
        submit.disabled = false;
        submit.textContent = "Add to map";
    }
    map.setView([lat, lng], 10);
    closeModal();
});

/* ---------- Export sightings as JSON ---------- */

function exportSightingsAsJSON() {
    const payload = {
        exportedAt: new Date().toISOString(),
        count: sightings.length,
        sightings: sightings.map((sighting) => ({
            species: sighting.species || "",
            suggestedSpecies: sighting.suggestedSpecies || null,
            verified: !!sighting.verified,
            uploader: sighting.uploader || "",
            date: sighting.date || "",
            location: {
                lat: sighting.lat,
                lng: sighting.lng,
                label: sighting.locationLabel || ""
            },
            image: sighting.image || null
        }))
    };

    const blob = new Blob(
        [JSON.stringify(payload, null, 2)],
        { type: "application/json" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download =
        `slitherph_sightings_${new Date().toISOString().slice(0, 10)}.json`;

    document.body.appendChild(link);

    link.click();
    link.remove();

    URL.revokeObjectURL(url);
}

document
    .getElementById("exportDataBtn")
    .addEventListener("click", () => {
        if (sightings.length === 0) {
            alert("No sightings to export yet.");
            return;
        }

        exportSightingsAsJSON();
    });

/* ---------- Initialize ---------- */

onValue(ref(database, ".info/connected"), snapshot => {
    connected = snapshot.val() === true;
    syncStatus.textContent = connected ? "" : "Connecting to the sightings database…";
});
function updateSightings(next) {
    const selectedId = sightings[currentPanelIdx]?.id;
    sightings = next;
    renderMarkers();
    if (simulation && selectedProvince) {
        showProvince(selectedProvince, selectedId);
    } else if (selectedId) {
        const index = sightings.findIndex(item => item.id === selectedId);
        if (index >= 0) showInfoPanel(index);
        else clearInfoPanel();
    }
}

function readSightings(snapshot) {
    const entries = [];
    snapshot.forEach(child => {
        entries.push({ ...child.val(), id: child.key });
    });
    return entries;
}

function showReadError() {
    document.getElementById("readError").textContent = "Could not load sightings. Check the Firebase read rules.";
}

if (simulation) {
    let examples = [];
    let practiceSubmissions = [];
    onValue(ref(database, "reviewTestSeed"), snapshot => {
        examples = readSightings(snapshot);
        updateSightings([...examples, ...practiceSubmissions]);
    }, showReadError);
    onValue(reports, snapshot => {
        practiceSubmissions = readSightings(snapshot);
        updateSightings([...examples, ...practiceSubmissions]);
    }, showReadError);
} else {
    onValue(reports, snapshot => updateSightings(readSightings(snapshot)), showReadError);
}

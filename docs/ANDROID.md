# Install Melora on Android

Melora's first mobile release is an installable Progressive Web App (PWA), not a native APK.

## Before you start

The service must be deployed and available over HTTPS. The initial Render deployment requires approval by someone signed in to the Render account.

## Install using Chrome

1. Open the deployed Melora website in Google Chrome on Android.
2. Wait for the studio to load.
3. Open Chrome's three-dot menu.
4. Choose **Install app** or **Add to Home screen**.
5. Confirm, then launch Melora from the new home-screen icon.

If the install option is missing, reload the HTTPS page and check the menu again. Wording varies by Chrome version.

## Offline behaviour

The interface shell can be cached for repeat opening. Uploading, analysis, restoration and downloads still require an internet connection.

## Current limitations

- This is a PWA, not a native Android APK.
- Restoration currently uses experimental digital signal processing (DSP), not AI.
- Avoid confidential recordings until authentication, rate limits, retention controls and production security protections are implemented.

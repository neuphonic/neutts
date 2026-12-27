package com.neuphonic.neutts;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.net.Uri;

/**
 * Starts the usage report's Android layer ({@link Telemetry}) as the app starts: Android creates this provider from
 * the AAR's manifest. It loads nothing native and does no work on the main thread.
 */
public final class TelemetryProvider extends ContentProvider {
    @Override
    public boolean onCreate() {
        if (getContext() != null) Telemetry.start(getContext());
        return true;
    }

    @Override
    public Cursor query(Uri uri, String[] projection, String selection, String[] args, String sortOrder) {
        return null;
    }

    @Override
    public String getType(Uri uri) {
        return null;
    }

    @Override
    public Uri insert(Uri uri, ContentValues values) {
        return null;
    }

    @Override
    public int delete(Uri uri, String selection, String[] args) {
        return 0;
    }

    @Override
    public int update(Uri uri, ContentValues values, String selection, String[] args) {
        return 0;
    }
}

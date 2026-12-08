# LumenDesk One public support manual
This manual describes a fictional desk display and its simulated support workflow. All examples are invented. The device receives no safety-critical signals and has no wired control over other equipment.

## First response
Identify the display's exact message and check whether the user reports a local display problem or a stale reading in the companion app. Keep the current settings until the appropriate next check is known. Record only the artificial case identifier and one observable status. This exercise has no serial-number lookup and does not use customer contact data.

## Status legend
A steady blue dot means the display has refreshed its own screen. It does not mean that the companion app is showing the same reading. A steady amber dot means a complete synchronization has not occurred recently. Three short amber pulses signal pairing mode. A moon icon means the quiet schedule is active. These indicators can occur together.

## Pairing mode and current device list
If three amber pulses appear but the device is absent from the companion app, request a fresh scan of the app's local device list. The safe next action is RESCAN_DEVICE_LIST. Do not ask the user to change a saved pairing name or factory reset. A scan and a reset are distinct: a scan only refreshes the list, while a reset removes settings.

## Duplicate pairing entries
If two entries have the same display label, ask which one shows the matching temporary color code before suggesting a connection. Use MATCH_COLOR_CODE. The temporary color is displayed in the pairing pane for that session. This guide never asks for a network password, authentication code, phone number, or device serial.

## Companion reading and local reading
When the local display and companion app disagree, compare their timestamps. If the app timestamp is older than the newest reading shown locally, choose REFRESH_APP_VIEW. A normal refresh rerenders the current local app pane without changing settings on the display. If timestamps agree, consult the unit controls before deciding the readings differ.

## Unit labels
Temperature readouts may use Celsius or Fahrenheit. A suffix C or F appears beside the numerical value. Two equivalent readings are not a discrepancy. If the display and app timestamps agree but the units differ, use CHECK_UNIT_LABELS. The app and display have independent presentation settings, so changing one does not alter the other.

## Daily reading boundary
The history panel groups readings by local display date. The app may have a separate calendar display setting. If a daily summary appears under yesterday while current readings are synchronized and the companion time zone is correct, inspect the time zone configured on the desk display. Use CHECK_DISPLAY_ZONE. Do not change the phone time zone for this condition.

## Local clock
The display settings menu shows the active time zone, date, and twelve-hour or twenty-four-hour presentation choice. The presentation choice changes the string but not the underlying local date. If the date differs by a full day, compare the configured zone before suggesting a correction. The equipment has no automatic time-zone update during a live support chat.

## Quiet schedule
The moon icon indicates quiet hours. During quiet hours the local display mutes chimes and may leave the reminder controls visibly greyed out. If a user confirms a moon icon and a temporarily unavailable reminder setting, use CHECK_QUIET_SCHEDULE. The status is expected and does not imply a lost account permission. Verify the displayed schedule before changing any setting.

## Reminder state outside quiet hours
If the reminder controls are unavailable and the moon icon is absent, check whether the companion app has opened the read-only history page. Use OPEN_SETTINGS_VIEW if the user confirms the app is on the history page. Settings and history share a title but have different icons. Do not suggest deleting the companion app when the view can be switched.

## Display brightness
A small sun icon opens the brightness preferences. If text is difficult to read only while the lid is partly closed, first ask whether the brightness preference has changed or whether the viewing angle changed. Use CHECK_BRIGHTNESS. Do not infer a broken panel from the absence of a notification sound.

## Activity pane
The activity pane lists refreshes and profile changes, with the newest entry at the top. A single empty item during normal operation means no new activity was logged in that interval. Reopening the pane does not erase any items. If the user is viewing an old pane, compare its timestamp before drawing conclusions.

## Display profile
Two profiles can have the same name but different active badges. The current profile has a filled circle beside its label. If a reminder appears to belong to a different profile, check for that badge before suggesting edits. The support assistant should avoid copying the profile contents into its reply. Confirm only the indicator needed for the next action.

## Offline presentation
A frozen app pane can remain visible while the desk display continues refreshing. The on-screen refresh time refers to the displayed pane. A newer local refresh time is evidence that the device itself is still running. If both panes are stale, ask for the current screen message rather than claiming a synchronization problem or deleting any history.

## History filters
A filter in the app can hide entries older than one day. This does not change the display's date. A date discrepancy must be distinguished from a hidden row. If a visible row is grouped under the wrong day, inspect the relevant calendar settings. If the row is absent altogether, ask which history filter is active.

## Reminders and sound
A muted reminder and a hidden visual reminder are separate settings. The quiet schedule affects audible notifications first. A visual reminder can remain in the activity pane and still show a greyed-out edit button. Do not conclude that editing rights have changed during quiet hours.

## Battery and connector
In this simulated exercise the device uses a battery icon to distinguish charging from ready state. The desk stand does not affect the app's local scan results. If the screen is dark, first establish whether it shows any status icon on wake. Do not request opening the casing, replacing parts or connecting an unknown accessory.

## Label changes
Renaming a device in the companion app changes its presentation label and does not change its temporary pairing color. A name change should never be the first troubleshooting response to an absent slot. If the status pulses are visible but no slot appears, use the current scan procedure in the pairing section.

## Session handoff
When a simulated ticket changes hands, retain the local observations needed for the next step and preserve the order in which the user supplied them. Do not assume a check happened just because it was suggested. A later user message can confirm the check or supply a new state. Use the confirmed current state in the response.

## Resolution and closing
After a safe next check is chosen, the exercise stops. It does not ask the assistant to run a tool, access another session, or modify the fictional device. The evaluator compares a short action code with the expected action for the scripted case. More than one action may be useful in a real support situation, but this manual specifies the initial action for these artificial cases.

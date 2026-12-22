# Keep Kotlinx Serialization models & generated serializers
-keepattributes *Annotation*, InnerClasses, Signature, EnclosingMethod
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class com.novelvoice.reader.data.**$$serializer { *; }
-keepclassmembers class com.novelvoice.reader.data.** {
    *** Companion;
}
-keep class com.novelvoice.reader.data.** { *; }

# Keep Room database & generated implementations
-keep class * extends androidx.room.RoomDatabase { *; }
-keep class com.novelvoice.reader.data.AppDatabase_Impl { *; }

# Media3 ships consumer rules for its reflective entry points. Let R8 trim
# unused playback and session code instead of retaining both libraries in full.
-keep class com.novelvoice.reader.player.AudiobookService { *; }

# Suppress optional reflection warnings from OkHttp / Okio
-dontwarn okhttp3.**
-dontwarn okio.**
-dontwarn javax.annotation.**
-dontwarn org.codehaus.mojo.**
-dontwarn org.conscrypt.**
-dontwarn org.bouncycastle.**
-dontwarn org.openjsse.**

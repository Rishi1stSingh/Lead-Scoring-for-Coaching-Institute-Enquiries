import NewEnquiryForm from "../components/NewEnquiryForm";

/** Page with the new-enquiry form and its API result panel. */
export default function NewEnquiryPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Add new enquiry</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-600">
          Enter the ten enquiry details known after first contact and counselling. The API returns the score,
          the top three model reasons, and the suggested next action.
        </p>
      </div>
      <NewEnquiryForm />
    </div>
  );
}

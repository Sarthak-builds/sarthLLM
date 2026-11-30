import { PageHeader } from '@/components/layout/PageHeader'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { PretrainingTab } from './PretrainingTab'
import { SftTab } from './SftTab'

export default function TrainingPage() {
  return (
    <div>
      <PageHeader
        title="Training"
        description="How the 124M-parameter model was pretrained, what the curves show, and where instruction tuning stands."
      />
      <Tabs defaultValue="pretraining">
        <TabsList>
          <TabsTrigger value="pretraining">Pretraining</TabsTrigger>
          <TabsTrigger value="sft">Instruction tuning (SFT)</TabsTrigger>
        </TabsList>
        <TabsContent value="pretraining" className="mt-4">
          <PretrainingTab />
        </TabsContent>
        <TabsContent value="sft" className="mt-4">
          <SftTab />
        </TabsContent>
      </Tabs>
    </div>
  )
}
